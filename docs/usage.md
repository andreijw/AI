# Usage

Everything about running the code: install, train, record, export, benchmark, configure, and the development
commands. The [README](../README.md) is the front page; this page holds the details.

- [Installation](#installation): prerequisites, Windows, Linux and macOS, Box2D, manual setup
- [Training](#training): first run, one command per committed config, quick overrides, outputs, resuming
- [Recording](#recording): training videos, recording a trained agent
- [Export](#export): a trained policy to C, ONNX or JSON weights
- [Experiments](#experiments): benchmarking, configuration, curriculum, robustness
- [Environments and checkpoints](#environments-and-checkpoints): the wrapper, observation settings, the pipeline
- [Development](#development): tests, formatting, linting, types, security, Markdown, CI, pre-commit

Where the rest lives: [navigation.md](navigation.md) (installing the navigation libraries on a robot; the explanations
are in [learn/navigation/](learn/navigation/sim-and-sensors.md)), [results.md](results.md) (what each agent measured),
[agents.md](agents.md) (how each agent works), [ai-assistants.md](ai-assistants.md) (Claude Code setup).

## Installation

### Prerequisites

- Python 3.12+ (the version CI tests)
- pip or conda package manager

### Windows Quick Setup

From PowerShell in the repository root, run:

```powershell
.\setup.ps1
```

The script installs Git and Python 3.12 via `winget` if they are missing, creates a `.venv` virtual environment,
installs `requirements-dev.txt` (the five distributions, editable, with the dev tools) with the extras of
`./setup.sh`'s cpu profile but voice (video, Box2D, MuJoCo and the virtual robot; Box2D needs the MSVC C++ build
tools, see [LunarLander (Box2D)](#lunarlander-box2d)), and runs
the same checks as CI (Ruff, mypy, pytest). Flags: `-NonInteractive` (no prompts), `-SkipChecks`, `-Update` (upgrade Git
and Python with winget, and re-sync the packages to `requirements-lock.txt`), and `-InstallHooks` (`pre-commit
install`). Activate the environment afterwards with `.\.venv\Scripts\Activate.ps1`.

If script execution is disabled, run it once with `powershell -ExecutionPolicy Bypass -File .\setup.ps1`.

A script's output piped or redirected on Windows (`python compare_planner.py ... > report.txt`) is written in the
system's code page (cp1252), which has no `≥` and the other symbols some reports print, so the script stops with a
`UnicodeEncodeError`. Turn on Python's UTF-8 mode first: `$env:PYTHONUTF8 = "1"` in PowerShell. The comparison
and robustness scripts write their `--report` file, in UTF-8, before printing the report, so the file is saved
even when the printing fails.

### Linux and macOS Setup

```bash
./setup.sh                  # .venv, the CPU profile: requirements-dev.txt, video, box2d, mujoco, virtual (and voice) extras
./setup.sh --profile gpu    # .venv-gpu, adds PyTorch for the DDPG, TD3 and SAC backend (backend: torch); ~5 GiB
```

Each creates its environment if missing, brings its packages to the versions in `requirements-lock.txt` and runs the
CI checks (`--skip-checks` to skip). Both build Box2D for LunarLander and BipedalWalker first (see
[LunarLander (Box2D)](#lunarlander-box2d) below), and both install `rl-challenges`' `mujoco` extra for
[the MuJoCo tasks](#mujoco-tasks) and `rl-hardware`'s `virtual` extra, MuJoCo, for
[the virtual robot](#the-virtual-robot), and on Linux `rl-hardware[voice]` (Vosk, for
[speech recognition](#speech-recognition-with-vosk)); CI's test job installs neither PyTorch, Box2D, MuJoCo nor Vosk and
skips their tests; a separate Virtual Robot job installs MuJoCo (with software rendering) and runs the virtual robot's
tests. Both profiles, `setup.ps1` and CI's test job install the `onnx` extra (`onnx` and `onnxruntime`) for the ONNX
export.

### LunarLander (Box2D)

LunarLander and BipedalWalker need Box2D. Gymnasium's own extra (`pip install "gymnasium[box2d]"`) pins `box2d==2.3.10`,
which has no build for the Jetson's aarch64, so this project's `box2d` extra names `box2d-py`, which builds from source
with `swig` (about 90 seconds; it needs a C++ compiler and the Python headers, on Debian and Ubuntu `sudo apt install
build-essential python3.12-dev`). `./setup.sh` does it; by hand, inside the virtual environment:

```bash
pip install swig setuptools wheel -c requirements-lock.txt   # the lock holds the versions it was verified with
PATH="$PWD/.venv/bin:$PATH" pip install --no-build-isolation --no-binary box2d-py box2d-py -c requirements-lock.txt
pip install -r requirements-dev.txt -c requirements-lock.txt -e "./packages/rl-core[video,onnx,plot]" \
    -e "./packages/rl-challenges[box2d]"
```

On Windows, `setup.ps1` builds it the same way when the MSVC C++ build tools are installed (Visual Studio or its
Build Tools, with "Desktop development with C++"; it asks `vswhere` first). Without them it goes on without Box2D and
says so in its summary; with them, a failed build stops it. Without Box2D the LunarLander and BipedalWalker
challenges are still listed, and building their environment fails at once with these steps: `BaseEnvWrapper`
checks every Gymnasium Box2D environment (`rl_core.environments.missing_simulator`) before `gym.make`, so a new Box2D
challenge gets the same message.

### MuJoCo tasks

InvertedPendulum-v5, InvertedDoublePendulum-v5, Hopper-v5, HalfCheetah-v5 and Reacher-v5 run in MuJoCo, through
`rl-challenges`' `mujoco` extra: Gymnasium's own `mujoco` extra (MuJoCo, and `imageio`, which every Gymnasium MuJoCo
environment imports when it is made) and `mujoco` at the floor `rl-hardware`'s `virtual` extra declares. MuJoCo ships
prebuilt wheels, the Jetson's aarch64 included. `./setup.sh` installs it; by hand, inside the virtual environment, from
the checkout's root:

```bash
pip install -e "./packages/rl-challenges[mujoco]" -c requirements-lock.txt
```

`setup.ps1` installs it too. Without it the challenges are still listed, and building their environment fails at
once with that command: `BaseEnvWrapper` checks every Gymnasium MuJoCo environment
(`rl_core.environments.missing_simulator`) before `gym.make`, as for Box2D. That check is new in `rl-core` 0.3.1;
with 0.3.0 the build fails inside `gym.make` with Gymnasium's own message instead. Recording renders
offscreen through MuJoCo's GL backend (`MUJOCO_GL`: `egl` on a headless Linux machine, `osmesa` for software rendering).
CI's test job does not install the extra, so the tests that build the environment skip there; the config and install
tests run. Hopper's and HalfCheetah's SAC and TD3 configs train on the PyTorch backend, so they run from `.venv-gpu`:
`./setup.sh --profile gpu` installs the `mujoco` extra there too.

Every time HalfCheetah-v5 is built, MuJoCo 4.x prints `WARNING: compiler attribute 'settotalmass' is deprecated and
will be removed in a future release: ...` to the terminal: Gymnasium's `half_cheetah.xml` sets that attribute. It is
harmless, and it comes from MuJoCo's C compiler, not Python's `warnings`, so it cannot be filtered there; the other
MuJoCo tasks do not print it.

Reacher-v5 solves at a 100-episode training average of -5, not Gymnasium's `reward_threshold` of -3.75, as the
maintainer decided on 2026-12-20: every step charges the squared torques, and the training average includes the
exploration noise, which wastes torque and moves the fingertip off the target. Its SAC and TD3 configs run in NumPy
from `.venv`, as the pendulums' do ([the challenge page](learn/challenges/reacher.md)).

### Taxi (rendering)

Taxi-v4 trains with Gymnasium alone, from 1.3.0, which registers it; an older Gymnasium is told so when the environment
is built. Its frames (`render_mode: rgb_array` or `human`, `record.py`'s videos) are drawn with pygame-ce, which
`rl-challenges`' `toy-text` extra names, as Gymnasium's own `toy-text` extra does. `./setup.sh` and `setup.ps1`
install it; by hand, inside the virtual environment, from the checkout's root:

```bash
pip install -e "./packages/rl-challenges[toy-text]" -c requirements-lock.txt
```

`render_mode: ansi` draws the grid as text and needs nothing. CI's test job does not install the extra, so the
rendering tests skip there.

### Manual Setup (any OS)

1. Clone the repository:

```bash
git clone https://github.com/andreijw/AI.git
cd AI
```

2. Install the five distributions under `packages/` in development mode, with the dev tools, from the
   repository root (pip reads the `./packages/...` paths relative to the current directory):

```bash
pip install -r requirements-dev.txt -c requirements-lock.txt
```

`requirements-lock.txt` pins every package's version (the lock); `requirements-dev.txt` names what to install,
rl-core with its `onnx` and `plot` extras. Plots need the `plot` extra (matplotlib), which rl-core does not require
since 0.2.0: without it the plot functions, `train.py --plot` and `benchmark.py` (unless `--no-plot`) stop at once
with `pip install 'rl-core[plot]'` (in a checkout: `pip install -e './packages/rl-core[plot]' -c
requirements-lock.txt`).

### On the robot: the GPIO header

The robot's GPIO code is the `rl-hardware` distribution. Its `gpio` extra installs `gpiod` 2.x (libgpiod's Python
binding, Linux only; a prebuilt wheel exists for aarch64 and x86-64), which `rl_hardware.linux_gpio` uses for the GPIO
chip, with edges stamped in the kernel. Install it where the robot runs, with the lock as constraints:

```bash
.venv/bin/python -m pip install -c requirements-lock.txt -e "./packages/rl-hardware[gpio]"
id -nG | grep -w gpio     # the user must be in the gpio group to open /dev/gpiochip*
.venv/bin/python -m rl_hardware.gpio_cli list    # read-only: every header pin, its line, and what holds it
```

To light an LED from Python, wire it from a GPIO pin through a series resistor to ground (or, with `active_low=True`,
from 3.3 V into the pin), and give an `Led` the chip and the pin's line offset (from `ORIN_NANO_HEADER`):

```python
from rl_hardware.led import Led, Pattern
from rl_hardware.linux_gpio import MonotonicClock, open_chip
from rl_hardware.orin_nano_pins import CHIP_LABEL, ORIN_NANO_HEADER

line = ORIN_NANO_HEADER.by_header(29).offset
with open_chip(CHIP_LABEL) as chip, Led.on_chip(chip, line, MonotonicClock()) as led:
    led.play(Pattern.blink(2.0, repeat=20))  # 10 s, then dark; or led.start(...) and led.stop()
```

The same from the shell, which needs `--pin` (there is no default pin), refuses a pin that is not a GPIO or a line
something holds, and leaves the LED dark and the line released on Ctrl-C, `SIGTERM` and `SIGHUP`:

```bash
.venv/bin/python -m rl_hardware.gpio_cli blink --pin 29 --hz 2 --seconds 10
```

CI and `./setup.sh` do not install the extra. The tests that touch the chip skip unless asked
(`RL_GPIO_HARDWARE=1`, and `RL_GPIO_LED_PIN` and `RL_GPIO_LOOPBACK_PIN` for the ones that drive a pin: TESTING.md
`GPIO-1` to `GPIO-5`). The header's pins are 3.3 V: never connect a 5 V signal to one, and never drive a line another
process holds.

### Driving the motors

`rl_hardware.drive.DifferentialDrive` turns the navigation stack's command, a forward speed `v` in m/s and a turn
rate `omega` in rad/s, into a signed duty in [-1, 1] for each of two motor channels (`rl_hardware.motors`), with the
same wheel model as the simulator (`WheelOdometry`). It scales a too-fast command down whole so the arc is kept, ramps
both wheels by `max_accel`, stops a wheel at 0 before it reverses, writes 0 at once on `halt()` (and ignores commands
until `resume()`), and writes 0 when no command has come for `watchdog_ns`. A real board's backend, the Pi-Plates
MOTORplate's, is below; the fake board on a virtual clock shows what the drive writes, with no sleeping:

```python
from rl_hardware.drive import DifferentialDrive, DriveParams
from rl_hardware.fake_gpio import VirtualClock
from rl_hardware.fake_motors import FakeMotorBoard

clock = VirtualClock()
board = FakeMotorBoard(clock)
params = DriveParams(
    max_wheel_speed=0.5,  # m/s at full duty
    max_accel=1.0,  # m/s^2
    watchdog_ns=250_000_000,  # a command lasts 0.25 s
    period_ns=20_000_000,  # a tick every 20 ms
)
with DifferentialDrive.on_board(board, 0, 1, clock, params) as drive:
    drive.command(0.3, 0.5)  # 0.3 m/s forward, turning left at 0.5 rad/s
    for _ in range(10):  # on the robot, drive.start() ticks on a thread instead
        clock.sleep_ns(params.period_ns)
        drive.tick()
    # (0.143, 0.2) after 0.2 s: on the way to (0.25, 0.35), both wheels by one fraction
    print(drive.speeds)
    clock.sleep_ns(params.watchdog_ns)
    drive.tick()  # no new command for 0.25 s: the watchdog writes 0 to both motors
    print(board.duty(0), board.duty(1))  # 0.0 0.0
print(board.held)  # frozenset(): closing the drive released both channels
```

`board.writes` holds every `DutyWrite(time_ns, channel, duty)`, for tests. The watchdog runs in the process: after
`SIGKILL` or a crash it is gone, and the MOTORplate has no failsafe of its own. A second process, the motor guardian,
covers that (below).

#### The Pi-Plates MOTORplate

`rl_hardware.motorplate.MotorPlate` is the backend for the Pi-Plates MOTORplate, a `MotorBoard` whose channels 0 to 3
are the plate's DC motors 1 to 4. It talks to the plate over SPI (`rl_hardware.linux_spi.LinuxSpiDevice`, the kernel's
spidev driver through the standard library alone) with a FRAME line on the GPIO chip, following the pi-plates library
11.0, the board's only specification. It needs no package beyond the `gpio` extra above, which the FRAME line uses.

The plate sits on the 40-pin header and uses SPI0 chip select 1 (header pin 26, `/dev/spidev0.1`) and header pin 22
for FRAME. The header's pins are GPIO until muxed, so once, on the robot, run `sudo /opt/nvidia/jetson-io/jetson-io.py`,
enable the SPI controller on pins 19, 21, 23, 24 and 26 (SPI0 in `ORIN_NANO_HEADER`), leave the one on pins 13, 16, 18,
22 and 37 (SPI1) off, save and reboot. SPI1 must stay off because pin 22 is its MISO: muxed to SPI, it would no longer
be FRAME. SPI1's chip select 1 is pin 16, where the plate's ACK line sits, and pin 15 carries the plate's SRQ; this
backend reads neither. The device file belongs to the `gpio` group, like the GPIO chip. The motors need their
own supply, never the Jetson's, with a common ground.

The first run is `probe`, with the motor supply off. It checks the board (a Jetson Orin), requests the FRAME line,
opens the SPI device, and opens the plate: that checks the plate answers at its address (ADDR) and resets it (RESET),
which stops every motor. It then reads the plate's ID and hardware and firmware revisions; it drives no motor. `stop`
does the same opening, then sends STOP to all four motors:

```bash
ls -l /dev/spidev0.1                                  # group gpio; present whether or not the pins are muxed
.venv/bin/python -m rl_hardware.motorplate_cli probe  # --address 0-7 (the plate's jumpers, default 0), --bus 0, --cs 1
.venv/bin/python -m rl_hardware.motorplate_cli stop   # stop all four motors: the recovery after a killed process
```

`probe` prints `MOTORplate at address 0: ID '<id>', hardware <x.y>, firmware <x.y>; /dev/spidev0.1, FRAME on pin 22
(line 123). Reset: its motors are stopped.` What the real plate answers for its ID and revisions has not been read yet
(TESTING.md `MOT-1`). No answer at the address (wrong jumpers, the plate not seated, SPI0 not enabled) stops it with
exit status 2 and says which to check; so does a FRAME line another process holds, before a byte is sent.

In code, the plate takes the chip, the SPI device, a clock and FRAME's line offset, and is the board a
`DifferentialDrive` drives (`DifferentialDrive.on_board(plate, 0, 1, clock, params)`, as above):

```python
from rl_hardware.linux_gpio import MOTOR_SIGNALS, MonotonicClock, exit_on_signals, open_chip
from rl_hardware.linux_spi import LinuxSpiDevice
from rl_hardware.motorplate import MotorPlate
from rl_hardware.orin_nano_pins import CHIP_LABEL, ORIN_NANO_HEADER

frame = ORIN_NANO_HEADER.by_header(22).offset
with (
    open_chip(CHIP_LABEL) as chip,
    exit_on_signals(
        MOTOR_SIGNALS
    ),  # kill, a lost terminal, Ctrl-\ and Ctrl-Z leave the block and stop the motors
    MotorPlate.on_chip(chip, LinuxSpiDevice(0, 1), MonotonicClock(), frame) as plate,
):
    print(plate.info())  # PlateInfo(ident=..., hardware=..., firmware=..., address=0)
```

The board's own acceleration is always set to 0, since the drive ramps. While a motor runs, every write is sent
again (SPEED, or STOP for 0) even when it repeats the last: the plate answers nothing, so a lost SPEED or STOP is
put right by the next write. A lost CONFIG or START is not: the direction is only in CONFIG, so a CONFIG lost at a
reversal keeps the old direction until the next reversal (whether the plate takes a CONFIG while running is a step of
`MOT-2`). The device file exists whether or not jetson-io has muxed the pins to SPI: `probe` succeeding, or
jetson-io's own display, is what shows that the header is wired through.

**The MOTORplate has no failsafe.** It keeps its last speed until it is told otherwise, and the drive's watchdog dies
with the process. Closing the plate sends STOP to all four motors: on leaving its `with` block, on Ctrl-C, from an
`atexit` hook for a plate never closed (while the chip of its FRAME line is open), and, inside
`exit_on_signals(MOTOR_SIGNALS)`, on `SIGTERM`, `SIGHUP`, `SIGQUIT` (Ctrl-\), `SIGTSTP` (Ctrl-Z), `SIGTTIN` and
`SIGTTOU`. A second signal does not cut the close short: inside that block, those within 1 s of the first are dropped.
So Ctrl-Z ends `motorplate_cli` rather than suspending it: a suspended process writes nothing, and its motors would
run on. `exit_on_signals()` with no argument takes `SIGTERM` and `SIGHUP` only (`linux_gpio.EXIT_SIGNALS`), which is
not enough where motors run. On Windows, which has none of the others, `MOTOR_SIGNALS` is `SIGINT`, `SIGTERM` and
`SIGBREAK` (Ctrl-Break), and `EXIT_SIGNALS` is `SIGTERM` and `SIGBREAK`: the lists hold the signals the platform has,
so `linux_gpio`, and the voice and virtual-robot launchers that import it, import there. Closing the console window
on Windows still ends the process at once, without the close, and so do `taskkill` and `os.kill`: there SIGTERM is
caught only when the process raises it itself.

A process ended by `SIGKILL`, by a crash in native code or by a signal not listed above, and one that is suspended
with `SIGSTOP`, leaves the motors running until a STOP or a RESET. Cut the motor supply, or end the process (`kill -9
<pid>`: while it lives it holds the FRAME line, and `stop` is refused), then run `.venv/bin/python -m
rl_hardware.motorplate_cli stop`. `stop` tries for 2 s while something holds the plate.

**The motor guardian** (`rl_hardware.motor_guardian`) does that by itself. `rl_hardware.voice listen --drive` always
runs with one; `motorplate_cli spin` has none, so the paragraph above is about `spin` and about a program of your own
without one. It is a second process, started before the plate is opened, that the drive tells of every motor write:

- When the program dies without closing the plate, it resets the plate, which stops every motor, and sends the STOPs.
- When the program gives no sign for 0.5 s (frozen, suspended with `kill -STOP`, stuck in a motor write, or dumping core
  in a crash), it kills it with `SIGKILL` first, then does the same. A debugger's breakpoint counts as frozen.
- It says what it did only after the motors have stopped, and tries for 30 s if the plate is held or does not answer.
  After 1 s without success it tells you to cut the motor supply, and goes on trying. If its own SPI transfer hangs it
  can say nothing, so cut the supply when a wheel turns on for more than 2 s.
- If the guardian itself is lost, a motor write fails, the next one if it died and within about 1 s if it is suspended,
  and the program stops its motors and ends.

In your own program, start it outside the plate and drive the board it hands you:

```python
from rl_hardware.linux_gpio import MOTOR_SIGNALS, MonotonicClock, exit_on_signals
from rl_hardware.motor_guardian import guarded, started
from rl_hardware.orin_nano_motorplate import open_motorplate

with (
    exit_on_signals(MOTOR_SIGNALS),
    started(0) as guardian,  # the plate's address
    guarded(lambda: open_motorplate(MonotonicClock()), guardian) as board,
):
    ...  # DifferentialDrive.on_board(board, ...), then start(): its thread writes at every tick
```

The 0.5 s count from the first motor write until every channel is released, which `DifferentialDrive.close()` does; a
program that writes duties without a drive must repeat them within that time or release its channels.

It does not cover both processes killed at once (`killall -9 python`, a service manager that kills the group), a
kernel hang, the system's suspend, or a fault of the board: the motor supply's switch stays in reach.

A motor write that has not returned after 0.5 s makes the drive's `command()`,
`halt()`, `resume()` and `close()` raise `MotorError` instead of waiting, so that the plate's own close is reached;
that waits 1 s more, then sends the STOPs, so without a guardian the motors can run on for about 1.5 s. If the SPI bus
itself is stuck, only the motor supply's switch helps. Lift the wheels off the ground for the first runs.

##### Calibrating the drive, wheels lifted

The drive needs each wheel's top speed, dead zone and direction (`DriveParams`). They are measured with the robot on
a stand, its wheels off the ground, the motor supply's switch within reach and `motorplate_cli stop` typed in a second
terminal (TESTING.md `MOT-2`). `spin` drives one channel at one duty and says when to count the wheel's revolutions;
`spin --breakaway` finds the duty at which a wheel starts from rest:

```bash
# Channel 2 at duty 0.5: ramps up over --ramp 0.5 s, holds --settle 1.0 s, then 10 s to count (at most 60)
.venv/bin/python -m rl_hardware.motorplate_cli spin --channel 2 --duty 0.5 --seconds 10 --yes-wheels-lifted
# Steps the duty from 0 by --step 0.01 every --hold 0.5 s towards -0.6; press Ctrl-C when the wheel starts
.venv/bin/python -m rl_hardware.motorplate_cli spin --channel 2 --duty -0.6 --breakaway --yes-wheels-lifted
```

`spin` refuses to run without `--yes-wheels-lifted`. It ramps up from rest rather than starting at full duty, whose
stall current is the largest, writes the duty every 20 ms so a lost frame is put right at once, and always ends with
the motor stopped (also on Ctrl-C, Ctrl-Z and `SIGTERM`). It prints `Spinning channel 2 at duty 0.5: count from now
for 10 s.` when the count starts and `Now stop counting: the motor is stopped.` when it ends; a slow-motion phone video
of a mark on the tyre makes the count easier. `--breakaway` prints each duty as it steps and, on Ctrl-C, `breakaway at
duty <d>: the motor is stopped.`: the duty the wheel started on, give or take a step for your reaction.

Find each wheel's breakaway each way first, then spin it each way at duties from there up to 1.0, every 0.1 (at
least five that turn it: the fit's intervals need five), and log every result as a row of a CSV file (the start of
one):

```text
kind,wheel,duty,seconds,revolutions
spin,left,0.5,10,14.5
spin,left,-0.5,10,-14.0
spin,left,0.3,10,0
breakaway,left,0.31,,
spin,right,0.5,10,-15.0
breakaway,right,-0.29,,
```

`kind` is `spin` or `breakaway`, `wheel` is `left` or `right`, and `duty` is the duty written, with its sign. A spin
row has the counted window in `seconds` and the `revolutions` counted in it, **positive when the wheel turned the way
that moves the robot forward**, whatever the sign of the duty: above, the right wheel goes backward for a positive duty,
so it is inverted. A spin that did not turn the wheel has 0 revolutions; a breakaway row leaves both empty. Then fit
the log on the desk (no hardware, no extra), with the wheels' diameter in metres:

```bash
.venv/bin/python -m rl_hardware.drive_calibration --spins spins.csv --wheel-diameter 0.065
```

`rl_hardware.drive_calibration` fits each wheel's speed against the duties that turned it, each sign of duty apart,
and prints, for each wheel and direction, the dead zone and the top speed with their 95 % intervals (from five
turning duties), the largest duty that did not turn it and its breakaway, which static friction puts above the dead
zone of a turning wheel. It says when the two directions differ, then prints the `[drive]` lines: the slower wheel's
top speed as `max_wheel_speed`, each wheel's own dead zone, whether it is inverted, and a gain that trims the faster
wheel down. These are speeds with no load; the runs on the floor check them. The tool never edits a file: copy the
lines into the robot's drive settings, a TOML file kept on the robot outside the repository. Its keys are those of
`DriveParams` and `WheelOdometry`, times in milliseconds:

```toml
[drive]
max_wheel_speed = 0.42   # m/s at full duty: the slower wheel's, from drive_calibration
max_accel = 1.0          # m/s^2
watchdog_ms = 250        # a command lasts 0.25 s; must be longer than period_ms
period_ms = 20           # the control thread's tick
left_dead_zone = 0.18    # optional: dead_zone (default 0) for both, or each wheel's own
right_dead_zone = 0.2
left_inverted = false    # optional, default false
right_inverted = true
left_gain = 1.0          # optional, default 1.0
right_gain = 0.95

[odometry]
wheel_base = 0.2         # metres between the wheels' contact points
noise_per_metre = 2.5e-4 # optional, the default

[motorplate]
left_channel = 2         # any two different channels; 2 and 3 (M3, M4) have the finer PWM
right_channel = 3
address = 0              # optional, the plate's jumpers, default 0
```

`rl_hardware.drive_config.load_drive_config(path)` reads it into a `DriveConfig` (`params`, a `DriveParams`;
`address`, `left_channel`, `right_channel`), and `parse_drive_config(text)` does the same from a string. A missing,
unknown or wrongly typed key is refused by name, and so are a watchdog no longer than the period and both wheels on
one channel. The wheels may be on any two different channels: channels 0 to 3 are the plate's motors M1 to M4, and a
duty of 1.0 is full power on each. The pi-plates library takes a speed of 0 to 100 % on every motor and itself sends
five eighths of the raw value on M1 and M2 (`(speed * 5) >> 3`, at most 639 where M3 and M4 take up to 1023), which is
that pair's full power on a coarser PWM, not five eighths of the power. Put the wheels on M3 and M4 (channels 2 and 3)
for the finer, 10-bit PWM; `MOT-2` checks that channel 0 or 1 at duty 1.0 reaches the speed of 2 or 3.

**Rehearsing on a simulated plate.** `--simulate` runs `probe`, `stop` and `spin` through the real driver on
`rl_hardware.motorplate_sim.SimulatedPlate` (a fake chip and SPI device, the plate simulated at its pins, and wheels
on it) instead of the header: it touches no pin, SPI device or board check, so it runs on any machine, and its first
line, `SIMULATED: ...`, says that nothing it prints is evidence for `MOT-1` or `MOT-2`. It runs in real time
(`rl_hardware.fake_gpio.PacedClock`, a virtual clock held to the wall clock without drift); `--fast` runs it as fast
as it computes. `--fast` and `--seed` without `--simulate` are refused. The simulated wheels
(`rl_hardware.motorplate_sim.DEFAULT_WHEELS`) are the left on channel 2 and the right, wired backward, on channel 3,
0.065 m across, each with dead zones and top speeds that differ by direction and a breakaway above the dead zone
(static friction: once turning, a wheel keeps turning down to its dead zone). A channel with no simulated wheel says
so, and `--address 1` fails as on the robot (the simulated plate is at address 0):

```bash
.venv/bin/python -m rl_hardware.motorplate_cli probe --simulate
.venv/bin/python -m rl_hardware.motorplate_cli spin --channel 2 --duty 0.6 --breakaway --yes-wheels-lifted --simulate --fast
.venv/bin/python -m rl_hardware.motorplate_cli spin --channel 2 --duty 0.5 --seconds 10 --yes-wheels-lifted --simulate --fast --seed 7
```

After `Now stop counting`, a simulated `spin` prints `Simulated count: <r> revolutions (forward positive).`: the count
a person would write down, to the nearest quarter turn with a Gaussian counting error of 0.15 revolutions (standard
deviation), from a seed it prints (`--seed N` repeats it). A simulated `--breakaway` presses Ctrl-C itself 0.2 s
after the wheel starts, as a person reacting would; the plate's 10-bit speed rounds a duty to the nearest 1/1023, so
the logged breakaway can be one `--step` above the truth. Log the results as on the robot and fit them with
`--compare-simulated`:

```bash
.venv/bin/python -m rl_hardware.drive_calibration --spins spins.csv --wheel-diameter 0.065 --compare-simulated
```

After the usual report it prints each fitted dead zone and top speed beside the simulated truth, `within its
interval` or `outside its interval`, whether each wheel's inversion agrees, and the `[drive]` lines a perfect fit
would give; a diameter other than 0.065 m is refused with it (TESTING.md `MOT-0`). The wheel model behind the truth is
`rl_hardware.wheel_model` (`MotorModel`, one direction's line, and `WheelTruth`, a whole wheel with its breakaway), and
`rl_hardware.drive_config.drive_settings` is the one rule that turns each wheel's dead zone and top speed into the
`[drive]` lines, for the fit and for the truth alike. Why a wheel has a dead zone and a breakaway, and how the fit
finds them, is taught in [Motors](learn/navigation/motors.md).

### The virtual robot

`rl_hardware.virtual` puts the drivers above on a generic two-wheeled base in MuJoCo, in a navigation room, so that
robot code runs unchanged before anything is wired: the motor board, the LEDs and three HC-SR04 sonars are emulated
behind the interfaces the drivers use on the robot, and one virtual clock runs the physics, the drive and the drivers.
It needs the `virtual` extra (MuJoCo, and imageio-ffmpeg for `--record`), which `./setup.sh` installs (both profiles)
and CI does not; by hand:

```bash
.venv/bin/python -m pip install -c requirements-lock.txt -e "./packages/rl-hardware[virtual]"
.venv/bin/python -m rl_hardware.virtual --seed 1                    # MuJoCo's viewer; needs a display
.venv/bin/python -m rl_hardware.virtual --headless --seconds 2      # no window: 2 s of virtual time, then exit
```

`--seed` draws the room, as the navigation simulator draws its layouts, and the sonars' noise. The command runs on the
robot runtime (below, The robot runtime), every 100 ms of virtual time, with the viewer's keys as the command
arbiter's user (`KeySource`, read from an `Inbox`): each key is read at the next tick, and the keys nudge a target
that is sent to the drive every tick, which keeps its watchdog fed:

| Key | Does |
| :--- | :--- |
| Up / Down | Speed up / slow down by 0.05 m/s (backward below zero) |
| Left / Right | Turn more to the left / right by 0.25 rad/s |
| Enter | `halt()`: both motors to 0 at once; commands, and the motion keys pressed while halted, are ignored |
| Home | `resume()`: the robot stays still until the next motion key |
| End | Blink the LED on top of the robot (5 Hz, twice) while it drives on |
| Insert | With `--explore`: explore again, from where the robot is, on the map so far (below, Reset and exploring again) |

Each tick reads one sonar, in turn, and once every sonar has been read the terminal prints their ranges
(`front 1.87 m, left 4.00 m (no_echo), ...`): every 300 ms with the packaged robot's three, every tick with one. It
also prints the arbiter's lines as the drive changes hands (`0.50 s  keys drive accepted: took the drive`, then
`keys stop accepted: halted` at Enter, and so on; below, The command arbiter). A run ends with the robot halted and
the LEDs dark; a run given `--seconds` runs the world on to it with the drive halted if the run ends a
tick before it, so a recording has `--seconds` times `--fps` frames. The viewer's camera follows the robot (the mouse
still orbits and zooms) and is paced to the wall clock at 60 frames a second; `--headless` runs as fast as it can.
Closing the window, the viewer's Quit (Ctrl+Q), SIGTERM, Ctrl-C and, on Windows, Ctrl-Break all stop the motors and
end the command; Ctrl-C exits with 130, Ctrl-Break with 149. One quirk:
the viewer itself still steps a paused simulation on Left and Right (its wheels' turn is not counted). The viewer's
Reset (its Simulation panel) puts the robot back at its start pose; its wheel angles carry on, so the encoders count
no travel for the jump, and a robot that was driving drives on from there. The viewer's own time restarts at 0; the
terminal's does not. With `--explore`, SLAM is told (below, Reset and exploring again).

`--voice FILE` speaks a voice script's phrases to the robot at their times, through the virtual microphone and voice's
listener, with voice as a source at user priority after the keys (below, Voice on the virtual robot's command line).

Without a display (over SSH, say) the command says so and exits with 2. The viewer can still run on a virtual screen:
`sudo apt install xvfb`, start `Xvfb :99 -screen 0 1280x800x24 +extension GLX &`, then run the command with
`DISPLAY=:99`. It renders in software there; `xdotool` (`xdotool search --name MuJoCo`, `xdotool key --window <id> Up`)
sends it keys and `xwd -root` takes a screenshot. To watch a drive without a display, record it instead (`--record`,
below).

In code, `VirtualRobot(arena, start)` gives the hardware as the robot would: `board` (a `FakeMotorBoard`, left on
channel `LEFT_CHANNEL` and right on `RIGHT_CHANNEL`), `chip` (a `FakeChip`; `sonar_pins[name]` is a sonar's trigger
and echo offsets, `led_pins[name]` an LED's offset), `clock` and `drive` (a `DifferentialDrive` that the clock ticks;
never call its `start()`). `advance(ns)` runs the world on, and a blocking driver call (`HcSr04.measure()`,
`Led.play()`) does too; `every(period_ns, action)` adds a repeating action, which must not call a driver itself. An
exception in a scheduled action comes out of the call that was waiting, and one from `advance()` closes the robot.
`true_pose()`, `wheel_angles()` and `sonar_pose(name)` are the simulator's truth, for tests and encoders.
`wheels=(left, right)`, two `WheelTruth`, is the wheels' truth (duty to rim speed, and which way each is wired); by
default it is `believed_wheels(params)`, the wheels the drive's `DriveParams` describe, each side's dead zone, gain and
inversion included. Give other wheels to emulate a calibration error or a motor wired against its settings (a
`breakaway_margin` is refused: it is not simulated here). A `DriveParams` wheel base other than the model's gives a
`UserWarning`, and the robot turns at another rate than commanded.
The sonars hear the 2D navigation arena, not MuJoCo's geometry.

```python
import numpy as np

from rl_hardware.hcsr04 import HcSr04, HcSr04Settings
from rl_hardware.virtual import VirtualRobot
from rl_navigation.sim.layouts import generate_layout

layout = generate_layout(np.random.default_rng(1))
with VirtualRobot(layout.arena, layout.start, seed=1) as robot:
    trigger, echo = robot.sonar_pins["front"]
    with HcSr04(robot.chip, robot.clock, HcSr04Settings(trigger, echo)) as sonar:
        robot.drive.command(0.2, 0.0)  # 0.2 m/s straight ahead
        # 0.4 s of virtual time; the default watchdog stops the motors 0.5 s after the last command
        robot.advance(400_000_000)
        print(robot.true_pose())
        print(sonar.measure())  # the world runs on while the driver waits for its echo
```

`--robot-xml PATH` (or `VirtualRobot(..., robot_xml=PATH)`) loads your own MJCF robot instead of the packaged base
(`packages/rl-hardware/src/rl_hardware/virtual/robot.xml`): an exported model with meshes beside it, nested bodies, any
gear and any number of sonars and LEDs. The names it must have and the rules it must follow are the robot model
contract, in the docstring of `rl_hardware.virtual.world` (`python -c "import rl_hardware.virtual.world as w;
help(w)"`). `build_world` refuses a model that breaks it with one `RobotModelError` naming every problem, and a file
that does not load naming the file; the command line prints them and exits with 3. Without `params`, `VirtualRobot`
takes the model's wheel base for the drive. With `--robot-xml`, the command line draws the room (`launch.room`) so that
its start keeps the model's footprint clear, and refuses a model too big for the 5 x 5 m room; without `--robot-xml`
the packaged robot gets the default room, so each seed draws the room it always did (passing the packaged file's path
sizes the room to its footprint, 0.136 m). `--check-model` loads the model and prints its wheel radius, wheel base,
wheel scales and footprint radius, each sonar's pins and mount and each LED's pin, then exits (0, or 3 with the
problems), running nothing. It adds a note when a wheel joint has no `armature`, since such wheels may slip:

```bash
.venv/bin/python -m rl_hardware.virtual --check-model --robot-xml tests/data/virtual_robot/robot.xml
```

[Driving your robot's model](external-robot-model.md) walks a downstream project through it: a minimal model,
exporting one from CAD, checking it and driving it.

`--drive-config ROBOT.toml` drives with the robot's own settings file, the one above (Calibrating the drive), instead of
the built-in settings; a missing file, or a wrong one by the key at fault, is refused with exit status 2:

```bash
.venv/bin/python -m rl_hardware.virtual --drive-config robot.toml --seed 1
```

The virtual wheels are wired as the file says: with `right_inverted = true` the drive writes the negative duties it
would write on the robot, and the virtual right wheel turns forward for them. So the file drives straight here even if
it is wrong about the real motors; `MOT-2` (TESTING.md) checks that on the robot. The Up and Down keys stop at the
file's `max_wheel_speed`. The `[motorplate]` section is checked but has no effect: the virtual robot has its own motor
board. The watchdog is the file's too. The run sends a command every 100 ms tick, so a watchdog under two ticks,
200 ms, is refused in every mode (`rl_hardware.runtime.check_watchdog`; exit status 2, before the robot starts): a
tick delayed by a sensor's reading would let it stop the robot between two commands. With `watchdog_ms = 250` the
drive never stops on its own, End's blink included. `--check-model`, which runs nothing, refuses `--drive-config`.

#### Exploring on the virtual robot's lidar

`--explore` hands the drive to SLAM and the frontier explorer (`SlamExplorer`; how it explores:
[learn/navigation/exploration.md](learn/navigation/exploration.md)): every 100 ms of virtual time they get the wheel
encoders' travel and a lidar scan, map the room and drive to its frontiers, until none is left. It runs the robot
runtime's SLAM session on the virtual robot's hardware, as a robot would (`SlamSession` on `SimHardware`, below): one
SLAM for the whole run, which explores first and keeps tracking the robot after the exploration has ended, so that the
robot can then go to poses on the map it built (`--go-to`, below).

```bash
.venv/bin/python -m rl_hardware.virtual --explore --seed 1                  # in the viewer
.venv/bin/python -m rl_hardware.virtual --explore --headless --seed 1       # until it ends, as fast as it can
.venv/bin/python -m rl_hardware.virtual --explore --seconds 60 --record explore.mp4
```

The lidar is the navigation simulator's robot lidar (`lidar(num_beams=360)`, 1 cm of noise) at the base's centre,
scanning the 2D room as the sonars hear it; the encoders read the physics' wheel angles with the drive's
`WheelOdometry` noise. In code they are `VirtualLidar(robot).read()` and `VirtualEncoders(robot).read()`
(`rl_hardware.virtual.sensors`), each on a stream of its own from the robot's seed. The navigation plans for the
model's footprint and drives at most at `sqrt(2 max_accel 0.15)` m/s, so that it can stop within 0.15 m, and at
2 rad/s.

The keys and the explorer share the drive through the robot runtime's command arbiter (below): the keys are the user
and the explorer is autonomy, so the user wins. The arrow keys nudge a speed and turn rate, as without `--explore`,
and take the drive from the explorer while either is not zero; bring both back to zero (Up as often as Down, Left as
often as Right) and the explorer has the drive again on the next tick, from wherever the robot now is. Enter halts and
Home resumes: after Home the keys stand still until a new arrow, and the explorer carries on. While halted the
exploration waits, its budgets included, and SLAM still maps each scan; while the keys drive it keeps mapping and its
budgets run. End blinks the LED
while the robot drives on. Each key is read at the next 100 ms tick, and the terminal prints who has the drive as it
changes, and every refusal once, with its reason:

```text
   0.00 s  explore drive accepted: took the drive
  10.10 s  explore drive ended: taken by keys
  10.10 s  keys drive accepted: took the drive from explore
  10.10 s  explore drive refused: keys (user) holds the drive
  14.10 s  keys drive ended: stopped sending
  14.10 s  explore drive accepted: took the drive
```

Each tick also reads one sonar, in turn, and a sonar line is printed once every sonar has been read (every 300 ms
with the packaged robot's three). `--headless` and `--record` end once the exploration has ended and the wheels have
stopped (with `--go-to`, once the last leg has ended; below), or at `--seconds`. The exploration runs as the task
executive's first task, its one without `--go-to` (`rl_hardware.runtime.executive`),
whose end is printed as it comes (seed 1: `54.30 s  explore task 1 of 1 (room) succeeded: complete (544 steps)`),
then how it ended (`exploration complete at 54.6 s (544 steps)`). An exploration that times out on its budget or is
lost asks for `(0, 0)` from then on, as one that completes does: it does not halt the drive. The viewer stays open
on the stopped robot. A Reset in the viewer puts SLAM's estimate back at the start pose too, and Insert explores
again (below, Reset and exploring again). `--keys FILE` presses its keys into the same loop; with `--headless` it
needs `--seconds`, since a script can leave the keys driving and the run would not end, and the run does not end
before the tick after the script's last key, so that a `reset` or `explore` there is acted on (nor before the tick
after a voice script's last phrase is acted on: Tasks by voice, below).
`--explore` refuses `--demo` (written for driving by hand), and its
`--drive-config` is held to the explorer's own 200 ms floor as well as the run's (above); without `--drive-config` it
drives on the built-in settings with the model's wheel base. SLAM is told the room's start pose
and size, in the room's frame, as a robot would be; after that the explorer sees only the lidar, the encoders and the
drive. A recording's map inset shows SLAM's map as it is built, under the robot's true path and pose:

![The virtual robot exploring room 1 on its lidar, SLAM's map growing in the inset](images/virtual_explore.gif)

`--save-map FILE.npz` saves the map SLAM built once the exploration has stopped, headless, recorded or in the viewer
(when the window is closed), so that a later session can load it:

```bash
.venv/bin/python -m rl_hardware.virtual --explore --headless --seed 1 --save-map room1.npz
```

It prints `map saved to room1.npz (280 x 280 cells at 0.025 m)`: the whole SLAM grid, at SLAM's 2.5 cm cells, the 5 m
room grown by 1 m on every side, with the room's box, which the planner crops it to and plans on in 5 cm cells. The file
is a saved map of format version 1 (`rl_navigation.mapping.saved_map`): the log-odds, the observed cells, the grid's
resolution, origin and log-odds model, the box, named places (`--place`, below) and a `meta` record of the command,
seed, the explorer's status and steps. `--save-map` needs `--explore` and a name ending in `.npz`, and before the robot
starts it refuses a file that already exists, a folder that does not, and a `FILE.npz.partial` left by a save that did
not finish. When SLAM lost the robot it saves nothing, even if a Reset found the robot again later, since the map may
hold scans at wrong poses: it prints `map not saved to <path>: SLAM lost the robot; ...` and exits with 4, as it does
when the save itself fails. Interrupted with Ctrl-C, it saves nothing. In code:

```python
from rl_navigation.mapping import SavedMap
from rl_navigation.sim import lidar

saved = SavedMap.load("room1.npz")  # MapFileError (a ValueError) for any file that is not one
grid = saved.grid(lidar(num_beams=360))  # an OccupancyGrid for this session's lidar
print(saved.planning_box, dict(saved.meta))
```

`SavedMap.load` refuses every other file with a `MapFileError` that names it, and never unpickles: another archive or
format version, a damaged or truncated file, a member compressed other than stored or deflated (refused before any
member is opened, as zipfile cannot bound the others' inflation), a member larger than a saved map allows (2048 x 2048
cells, 1000 places) or whose header declares more data than it holds, and content that breaks a rule of the format
(log-odds outside the model's clamps, a place outside the box).
`SavedMap.from_grid(grid, box, places=..., meta=...)` and `SlamNavigator.saved_map()` make one. `save` refuses an
existing file unless `overwrite=True`; it writes the map to a `.partial` file beside it, syncs it, then gives it the
name in one step that refuses a file that appeared meanwhile: a rename on Windows, a hard link elsewhere (on a file
system without hard links, such as FAT, an exclusive create of the name, then a rename over it), or with
`overwrite=True` a rename over the old file. On Linux and macOS it then syncs the folder. Once the map has its name,
a partial that cannot be removed or a folder that cannot be synced is a warning, not an error.

`evaluate_virtual_explorer.py` (repository root) explores seeded rooms the same way, headless, and judges the runs:

```bash
.venv/bin/python evaluate_virtual_explorer.py --first-seed 10000 --episodes 5 --records <scratch>/r.json
.venv/bin/python evaluate_virtual_explorer.py --from-records <scratch>/r.json --report <scratch>/report.md
```

Each room is `exploration_comparison.layout_case(seed)` with the packaged robot, the drive's default settings and the
robot's noise seeded by the room's seed. A run ends when the exploration does, or at the first touch of the room
(`VirtualRobot.room_contacts()`, checked every 10 ms) as `collision`, and is scored as `compare_explorer.py` scores its
rows: coverage of SLAM's map and the position RMSE of SLAM's estimate against the true pose. The report adds the gates
registered for the judged runs (TESTING.md `VR-6`): no contact, at least 97 of 100 complete, coverage of at least 0.99
in at least 95, and a 95th percentile pose RMSE of at most 60 mm. The run on rooms 90000 to 90099 passed all but
coverage, 89 of 100, as SLAM's drift drew walls about a cell thicker; the run on rooms 91000 to 91099, with SLAM's 2.5
cm matching grid, also passed all but coverage, 94 of 100 (docs/benchmarks/virtual_exploration_results.md). With SLAM's
map itself at 2.5 cm (2026-12-31), the tuning rooms reached 0.99 in 47 of 48 (44 on the 5 cm map), and the judged rooms
92000 to 92099 passed all four gates, coverage in 95 of 100. Rooms 10000 to 10047 are the tuning rooms; never play the
judged ones again.

#### Saving a map and going to a named place

A map saved with named places lets a later session go to one of them. `--place NAME=here` saves where SLAM has the
robot when the map is saved (below), and `--place NAME=X,Y` or `NAME=X,Y,THETA` a position in the room's frame,
in metres and radians (heading 0 by default); give `--place` once per place. Then `--map FILE.npz --go-to NAME` starts
a new session in the same room, which localizes on the saved map and drives to the place. Give `--go-to` again for
a route: the places are visited in that order, on the one localization (below). A place given by position needs no
`--save-map`: with `--explore` alone, `--go-to NAME` and voice go to it in the same run (Exploring, then going to
poses, and Tasks by voice, below); `NAME=here` needs `--save-map`, since it is known only when the map is saved:

```bash
.venv/bin/python -m rl_hardware.virtual --explore --headless --seed 10008 --save-map dock.npz --place dock=here
.venv/bin/python -m rl_hardware.virtual --map dock.npz --go-to dock --headless --seed 10008   # or in the viewer
```

The first prints `exploration complete at 47.5 s (472 steps)`, `map saved to dock.npz (280 x 280 cells at 0.025 m)`
and `place dock at (1.16, 3.83) m, heading -3.14 rad`; the second `0.00 s  go_to drive accepted: took the drive`,
its sonar lines, `4.80 s  go_to task 1 of 1 (dock) succeeded: reached (49 steps)` and `went to dock: reached at 4.8 s
(49 steps); 0.08 m from the place (true pose)`, exit status 0. The distance is the simulator's, from where the wheels
stopped; the robot's own estimate never sees the truth. A route of two legs on the same map, `--go-to dock --go-to
dock`, prints `4.80 s  go_to task 1 of 2 (dock) succeeded: reached (49 steps)` and `4.90 s  go_to task 2 of 2 (dock)
succeeded: reached (1 steps)`, the second leg starting where the first left the robot, exit status 0. The same route
with `--seed 10009` (another room) prints `4.90 s  go_to task 1 of 2 (dock) failed: localization lost`, `4.90 s  go_to
task 2 of 2 (dock) skipped: an earlier task failed` and `4.90 s  go_to stop accepted: halted`, exit status 5.

The go-to session runs the robot runtime's localize session (`MapSession` in `rl_hardware.runtime.localize`; the
localize loop, `MapNavigator`:
[learn/navigation/estimation.md](learn/navigation/estimation.md#on-a-map-the-robot-built)) under the task executive
(`rl_hardware.runtime.executive`), one task per place (`GoToTask`), as an autonomy source after the keys, as `--explore`
runs the explorer: the arrow keys take the drive from it, Enter halts it and Home resumes it. A stop pauses the leg
running and its timeout, and the resume carries on. It is told the room's start pose, as a robot would be, spreads the
filter's particles around it, and commands zero while the estimate settles; once the scan fits the map it plans a path
on the saved map and drives it, until its estimate is within 0.2 m of the place. Its noise is drawn from a stream of its
own (`rl_hardware.virtual.localize.localize_stream`), so it is not the exploring session's noise played again. Each
leg's end is printed as it comes, as `go_to task <n> of <count> (<place>) <end>: <why>`. `--headless` and `--record` end
once the route has ended and the wheels have stopped, but not before the tick after a key script's last key or after
the tick that acts on a voice script's last phrase (Tasks by voice, below), or at `--seconds`; the viewer stays open on
the stopped robot, the world running on, and prints how the last leg run ended once the window is closed. A Reset in
the viewer puts the robot back at its start without telling the filter, and a go-to that has ended does not run
again: the arrow keys still drive the robot, and restarting the command goes to the place again. Its `--drive-config`
is held to the same 200 ms watchdog floor as `--explore`'s. A go-to that does not reach its place exits with 5 and
says why. A leg that is lost, finds no path or runs out of time halts the drive, held as the go-to's stop (`go_to stop
accepted`): the keys' Home, or voice's "robot resume", lifts it, and the rest of the route is skipped (`skipped: an
earlier task failed`). A route with a place the map refuses is refused before the robot moves, and a route cut short
by `--seconds` or by closing the window reports its legs `unfinished: the run ended`:

| Line | When |
| :--- | :--- |
| `cannot go to dock: the map refuses the place (too_close)` | the place is off the map, unseen, in or too close to a wall |
| `cannot start the go-to to dock: ...` | the filter has no room for its particles at the start, for one |
| `localization lost at 4.9 s: the drive is halted` | the scan stopped fitting the map, or never did |
| `no path to dock at ... s: the drive is halted` | the planner finds no way through the saved map |
| `went to dock: not done after 300 s of running time, at ... s: the drive is halted` | five minutes of running, halts not counted (time the keys drive counts), and still not there |
| `went to dock: still driving when the run ended at ... s` | `--seconds` or the window ended the run first |

The estimate is trusted only while it explains the scan, so a wrong start is refused rather than driven on. In
another room, `--seed 10009` on the same map prints `note: the map was saved in the room of seed 10008; this is seed
10009` before the run and ends `localization lost at 4.9 s`, the robot not having moved. `--start-error DX,DY,DTHETA`
tells the go-to a start that far from the truth (metres and radians); with `--start-error 1,0,0` on seed 10008 it
ends lost the same way. A negative first number needs the `=` form, `--start-error=-1,0,0`, or the command line takes
it for a flag. The maintainer's rule for a 1 m start error is that the go-to either ends lost or settles within 0.1 m
of the true pose before any motion over 5 cm (CHANGELOG.md, 2026-12-23). On rooms
10000 to 10009 (2026-12-23), each saving `dock=here` and going back to it in a second session, every go-to reached its
place, 0.04 to 0.14 m from it, without touching anything; every wrong room (the next seed) and every 1 m start error
(nine rooms) ended lost before the robot moved. On SLAM's 2.5 cm map (2026-12-31) the same ten rooms reached their
place 0.04 to 0.11 m from it, and every wrong room and every 1 m start error (ten rooms) ended lost.

The save checks each place a later session would go to, from the room's start with the go-to's own settings, and
saves nothing when one fails: it prints `map not saved to <path>: place 'dock' at (4.21, 1.72) is where no path
reaches from the start` (seed 10020 on Windows on the 5 cm map SLAM drew before 2026-12-31; on its 2.5 cm map that
room's exploration ends where the start reaches it, as it did on Linux), or `... is closer to a wall than the robot's
footprint`, and exits with 4, as it does for a place outside the box, in a cell no scan reached or in an occupied one.

SLAM runs for the whole run (the maintainer's decision, 2026-12-24): after the exploration has ended it keeps mapping
and tracking the robot, through the drive's stop, any driving by the keys and halted ticks alike. So `here` is SLAM's
estimate when the map is saved, wherever the robot has been driven since, and it is never refused as stale. `start` is
reserved (`--go-to start` goes back to the start pose, below), so `--place start=...` is refused. A place that is not
`NAME=here` or `NAME=X,Y[,THETA]`, a name given twice, `--place` without `--explore` (`--place needs --explore`, with
`--map` too), `--place NAME=here` without `--save-map` (`--place dock=here needs --save-map: it is where SLAM has the
robot when the map is saved`), `--go-to` to a `here` place (`--go-to desk: place 'desk' is where SLAM is when the map
is saved, not known while the robot runs`), a map that does not load, a name the map does not hold (`--go-to
kitchen: the map has no place 'kitchen'; it has 'dock'`), `--map` with `--explore` or `--demo`, `--go-to` with neither
`--map` nor `--explore`, and `--start-error` without `--map` each exit with 2 before the robot starts.
In code, a saved map's places are `SavedMap.load(path).places`, a name to `(x, y, theta)`.

#### Exploring, then going to poses (--explore --go-to)

`--explore` takes `--go-to X,Y[,THETA]`, a pose in the room's frame in metres and radians (heading 0 by default), and
`--go-to start`, the room's start pose, and `--go-to NAME`, a place given as `--place NAME=X,Y[,THETA]` (no
`--save-map` needed); give `--go-to` once per leg. Once the exploration has ended, the same SLAM
session drives to each pose in turn on the map it has built, without saving it or starting another session. Each leg is
a task after the exploration's under the task executive, so the keys, voice, Enter and Home share the drive with it as
with a go-to on a saved map:

```bash
.venv/bin/python -m rl_hardware.virtual --explore --headless --seed 10008 --go-to 2.75,2.75 --go-to start
```

It prints `47.10 s  explore task 1 of 3 (room) succeeded: complete (472 steps)`, `56.70 s  explore task 2 of 3
(2.75,2.75) succeeded: reached (96 steps)` and `62.20 s  explore task 3 of 3 (start) succeeded: reached (55 steps)`,
then `exploration complete at 47.1 s (472 steps)` and `went to start: reached at 62.2 s (55 steps); 0.06 m from the
place (true pose)`, exit status 0. A leg's pose is checked against SLAM's map as it is when the leg starts; the plan
follows the map as it grows, and the leg arrives once SLAM's estimate is within 0.2 m of the pose, as a go-to on a saved
map does. With legs, the exploration's line gives the time the exploration ended, and the last line says how the last
leg that started ended, as with `--map`. `--headless` and `--record` end once the last leg has ended and the wheels have
stopped (after the sonar line at 62.60 s in the run above), or at `--seconds`. On rooms 10000 to 10009, each explored
and then sent to a free place near its middle and back to the start, every one of the 20 legs reached its pose, and
every run ended 0.04 to 0.06 m from the start by the simulator's pose (CHANGELOG.md, 2026-12-24, on the 5 cm map).

How the legs go when something fails (the maintainer's decisions, 2026-12-24):

- An exploration that runs out of its budget (`explore task 1 of 3 (room) timed out: the explorer's budget ran out`)
  still runs the legs: its map is still of use. One that SLAM lost (`failed: SLAM lost the robot`) skips them, asks for
  `(0, 0)` without halting the drive, and exits with 5.
- A leg whose pose the map refuses when the leg starts (off the map, unseen, in or too close to a wall) fails at once:
  with `--go-to 9,9`, `47.20 s  explore task 2 of 3 (9,9) failed: the map refuses the place (off_map)`, then `cannot go
  to 9,9: the map refuses the place (off_map)`. A pose is checked when its leg starts, not before the robot moves,
  since the map is built on the way.
- A leg fails when the planner finds no path for longer than one rescan turn, a full turn at the top turn rate (32
  steps, 3.2 s), during which SLAM may see the way open; when SLAM loses the robot; or after 300 s of running time.
- A failed leg halts the drive, held as the session's stop (`explore stop accepted: halted`) until the keys' Home or
  voice's "robot resume" lifts it, skips the legs after it and exits with 5, as a failed leg on a saved map does. A run
  ended by `--seconds` or by closing the window reports its legs `unfinished: the run ended` and exits with 5.

#### Reset and exploring again (Insert)

With `--explore`, the viewer's Reset tells SLAM that the robot stands at its start pose again: on the next tick SLAM's
estimate is put there, the map so far is kept and the next scan is matched against it, and a robot that SLAM had lost
is found again (`SlamNavigator.reanchor`). Insert asks for an exploration without moving the robot. What follows
depends on what the run is doing (the maintainer's decisions, 2026-12-24):

- **Exploring**: the same exploration carries on, from the start pose. With seed 1 and a Reset at 20 s it prints
  `55.40 s  explore task 1 of 1 (room) succeeded: complete (555 steps)` (544 steps without the Reset).
- **Going to a pose** (`--go-to`): the leg carries on, from the start pose. On room 10008 with a Reset at 52 s, during
  the first leg, the robot reaches the centre at 57.20 s and the start at 62.40 s, 0.04 m from it.
- **Ended** (the exploration complete, timed out or lost, or the last leg ended): the Reset adds a new exploration to
  the executive's list, which starts at once on the map so far. With seed 1 and a Reset at 60 s it prints `60.20 s
  explore task 2 of 2 (room) succeeded: complete (3 steps)`: the room was already mapped.
- **Insert** adds an exploration after whatever is still to run; on an ended list it starts at once, from where the
  robot is. While an exploration is running or waiting it is refused, and the refusal printed: `10.00 s  explore
  refused exploring again: an exploration is running or waiting`. A Reset while the list runs prints nothing of the
  kind: it has done its job, re-anchoring SLAM.

A new exploration has a budget of its own and forgets the banned targets of the one before. Neither key lifts a halt:
after Enter, or the halt of a failed leg, Home (or voice's "robot resume") is still needed before the explorer drives.
A task line printed after an exploration was added counts the longer list (`task 2 of 2`). Voice's "robot explore"
also explores again, but in place of the running task, not after the rest (Tasks by voice, below).

In a key script `reset` does what the viewer's Reset does and `explore` presses Insert (below, Key scripts), so this
runs headless. With a key script `explore.keys` holding the line `60 reset`:

```bash
.venv/bin/python -m rl_hardware.virtual --explore --headless --seed 1 --keys explore.keys --seconds 120
```

It prints `54.30 s  explore task 1 of 1 (room) succeeded: complete (544 steps)`, then `60.20 s  explore task 2 of 2
(room) succeeded: complete (3 steps)` and `exploration complete at 60.2 s (3 steps)`, exit status 0. With a key script
that last line gives the time the latest exploration ended; the run itself ends at the tick after the script's last key
at the earliest.

#### Following a person (--follow)

`--follow` puts a simulated person in the room and has the robot follow it on a camera, the follow of the robot
runtime (`rl_hardware.runtime.follow`) run as a task, as on a robot with a real camera and detector. Each `--person
X,Y` is a waypoint, in metres in the room's frame: the person stands at the first until 2 s after the follow starts
(so the robot sees it standing first), then walks them in order at `--person-speed` (0.25 m/s unless given) and stands
at the last; one `--person` is a person who stands. Alone the follow starts on the run's first tick, so the walk starts
at 2 s. A route that
comes within 0.2 m (the person's radius) of an obstacle, or leaves the room, is refused before the robot starts, naming
the leg, with exit status 5.

```bash
.venv/bin/python -m rl_hardware.virtual --headless --follow --seed 2 --person 0.75,4.25 --person 3.2,4.3 \
  --person 3.0,2.6 --seconds 25
```

It prints `0.00 s  follow drive accepted: took the drive`, sonar lines, `25.00 s  follow task 1 of 1 (follow)
unfinished: the run ended` and `follow: the person was within 0.60-1.85 m on 100 % of 248 ticks after it was found (mean
1.04 m, closest 0.78 m)`, exit status 0. The closing line is the simulator's measure, from the true poses: the share of
ticks, from the first sighting, with the person between the nearest the robot may come (0.6 m) and the distance it
trails a walking person at (1.25 m at 0.25 m/s) plus 0.6 m.

The camera (`VirtualPersonSensor`) sees 62 degrees wide and 6 m deep from 0.1 m ahead of the base's centre, behind no
obstacle; it takes 10 frames a second, each delivered 100 ms after it was taken and stamped with when it was taken, with
noise on the bearing and range and one frame in ten dropped, drawn from a stream of its own (the room's fourth), so the
robot's other streams are as without the person. The person collides with nothing, and neither the lidar nor the
sonars see it. The follow (the maintainer's settings, 2026-12-25):

- turns toward the person and closes to 1 m, slower off-axis, at most 0.3 m/s, and never reverses: a person who comes
  closer than 1 m is not backed away from. With its proportional law it trails a person walking straight at
  `1 + v / 1.0` metres (1.25 m at 0.25 m/s), more in turns, and loses a person faster than 0.3 m/s;
- heads for where the person was last seen while it is unseen, and stands while the camera gives no frame (0.5 s);
- ends after 3 s without a sighting (`target lost`), with no person found from its start (`no target seen`) or with no
  frame from the camera (`camera stopped`): the robot stands, and the task list goes on. A follow lasts at most 600 s.
  The exit status is 0 however it ended;
- does no obstacle avoidance: it drives straight at the person, cutting corners.

A person behind the robot at the start is never found: `--follow --seed 2 --person 2.5,2.0` prints `3.00 s  follow task
1 of 1 (follow) failed: no target seen` and `follow: the person was never found`. The keys outrank the follow, as they
do the explorer, and Enter halts it; the follow's clocks run on while halted, so a person may be lost in a halt.

With `--explore` the follow is the last task, after the exploration and its legs, over the SLAM session, which maps on
under it: the follow overrides SLAM's stop if SLAM loses the robot. It starts where the exploration ended, and the
person waits at the first waypoint until 2 s after it starts, so the first waypoint must be in the camera's view from
there:

```bash
.venv/bin/python -m rl_hardware.virtual --headless --explore --follow --seed 6 --person 1.9,4.55 --person 0.9,2.9 \
  --seconds 60
```

prints `28.20 s  explore task 1 of 2 (room) succeeded: complete (283 steps)`, `60.00 s  explore task 2 of 2 (follow)
unfinished: the run ended` and `follow: the person was within 0.60-1.85 m on 100 % of 317 ticks after it was found (mean
1.01 m, closest 0.87 m)`, exit status 0: the person, 0.9 m ahead when the exploration completes, is found at once and
trailed to the second waypoint. A person out of view there is never found: with `--person 3.0,3.0` the follow ends
`31.30 s  explore task 2 of 2 (follow) failed: no target seen`. Where an exploration ends depends on SLAM's map: seed
2's, the example here until SLAM's map became 2.5 cm (2026-12-31), now ends where its first waypoint is out of view.
`--follow` is refused with `--map` and `--demo`. The viewer shows the person as a blue capsule, and a recording's map
inset as a blue dot.

#### Recording the virtual robot

`--record OUT.mp4` renders the run offscreen to an H.264 MP4 instead of opening the viewer, so it needs no display.
It needs `--seconds`, refuses an `OUT.mp4` that already exists (it never overwrites) and prints
`wrote <n> frames to <path>`. Frame k shows virtual time k/fps, so a run gives `round(seconds * fps)` frames whatever
the machine's speed:

```bash
.venv/bin/python -m rl_hardware.virtual --demo --record demo.mp4
.venv/bin/python -m rl_hardware.virtual --keys my_drive.keys --seconds 10 --record drive.mp4 --seed 2
.venv/bin/python -m rl_hardware.virtual --record small.mp4 --seconds 5 --fps 60 --size 640x360
```

`--fps` (default 30) and `--size WxH` (default `1280x720`; both sides even, as H.264 needs, and at least 64) set the
frame rate and size; `--seconds` and `--fps` must be positive. Stopped with Ctrl-C, it says where the part recorded so
far is, as the file stays (remove it to record again). Each frame shows a camera
following the robot; MuJoCo's text overlay with the virtual time, the wheel speeds, whether the drive is running or
halted, the LED on or off and the latest sonar line (top left); the current key caption in a large font (bottom left);
and a map of the room with the robot's path and pose (top right, a third of the frame's shorter side; with
`--explore`, SLAM's map instead of the room: free white, occupied dark, never seen grey). The MP4 is
written by imageio-ffmpeg, which the `virtual` extra installs. Recording the demo (19.5 s at 1280x720 and 30 frames a
second, 585 frames) took 6.6 s on the Jetson Orin Nano and gave a 0.3 MB file (2026-12-07).

On Linux the command sets `MUJOCO_GL=egl` (EGL renders offscreen on the GPU without a display) unless `MUJOCO_GL` is
already set. Where no offscreen GL context opens it says so, names `MUJOCO_GL=osmesa` (software rendering,
which needs the OSMesa library installed) and exits with 2.

To watch an MP4 recorded on the robot over SSH, copy it to your machine (`scp robot:<repo>/demo.mp4 .`), or serve the
folder from the robot and open it in your browser through a tunnel:

```bash
python3 -m http.server 8000 --bind 127.0.0.1    # on the robot, in the MP4's folder
ssh -L 8000:127.0.0.1:8000 robot                 # on your machine; then open http://localhost:8000/
```

#### Key scripts

`--keys FILE` presses keys at set virtual times, as if typed in the viewer. It works with the viewer, `--headless` and
`--record` alike, and with `--explore`: a scripted key goes through the same queue as a pressed one (with
`--explore`, the same inbox), so a `halt` drops the motion keys after it until a `resume`, exactly as Enter does. One
event per line:

```text
# <seconds> <key>[*<count>] ... [# caption]       blank lines and lines starting with # are skipped
0.5   forward*4            # Up x4: forward at 0.2 m/s
3     blink
8.5   halt                 # Enter: halt
```

The keys are `forward`, `back`, `left`, `right`, `halt`, `resume`, `blink` and `explore` (Up, Down, Left, Right, Enter,
Home, End and Insert in the viewer); `*<count>` presses a key that many times. `reset` (without a count) puts the robot
back at its start pose, as the viewer's Reset does (`VirtualRobot.reset_to_start`). Only `--explore` acts on
`explore` and tells localization of a `reset`: without it `explore` does nothing, and `reset` moves the robot alone.
Events at the same time apply in the order written. The
caption after `#` is what a recording shows from that time on; without one it shows the keys as written. A line is
refused, naming its number, for an unknown key, a bad count (or any count after `reset`), a negative or non-numeric
time, a time earlier than the line before, or no key; a key later than `--seconds` is refused too.

`--demo` plays the packaged demo script (`packages/rl-hardware/src/rl_hardware/virtual/demo.keys`, which presses
every key at least once) with seed 3 for 19.5 s; `--seed` and `--seconds` override either, and `--keys` cannot be
given with it. Without `--demo`, `--seed`
defaults to 0.

### The robot runtime: one step on the virtual robot and the robot

`rl_hardware.runtime` runs a robot's loop body, its step, the same way on the virtual robot, on fakes and on the robot.
A step is any object with `step(now_ns, sensors) -> Outputs` (`RobotStep`): it gets the tick's time and the
`Sensors` (`scan`, `wheel_travel`, `ranges`, `drive_halted`, `events` and `detections`, each holding only what is new
this tick) and returns this tick's requests (`Outputs`: `command`, `halt`, `resume`, `lights`, `actuators` and
`sound`). It reads no clock and touches no hardware, so its outputs follow from its inputs alone. The robot's parts are
a `HardwareBundle`: only `drive` is required; `lidar`, `encoders`, `speaker` and `microphone`, and `range_finders`,
`lights`, `actuators` and `detectors` by name are optional, and a sensor the robot lacks reads None or nothing. The
runner reads no microphone: voice's listener does (below, Voice commands).

`run_virtual(step, bundle, world)` runs it on a virtual clock, single-threaded: `world` is the `VirtualRobot` (or
anything with a `clock` and `advance`), advanced from one tick to the next. `run_robot(step, bundle)` runs it on the
wall clock, from the main thread. Each tick, in order, the runner:

1. takes the tick's time, before reading any sensor;
2. reads the encoders, the lidar and **one** range finder in turn (sonars fired together hear each other's echoes),
   then each detector (a name with no new frame left out);
3. reads the drive's halt latch, then drains the run's `Inbox` into `Sensors.events` last: a source that halts the
   drive itself posts its stop first, so a halt the step sees comes with its stop. Another thread's `post` made
   before the drain, during this tick's sensor reads included, is seen by this tick's step; one made after it, by
   the next tick's;
4. calls the step;
5. applies its outputs: halt, then resume (skipped when halt is set too, so a stop wins), then the command, which a
   halted drive ignores; then each light (a `Pattern` starts on it, True or False sets it steady), each actuator by
   name and the sound, if any (below, Playing a sound). A light or actuator the bundle lacks, or a sound for a bundle
   with no speaker, is dropped, counted in `RunReport.dropped` and warned about once;
6. advances every light's pattern (`PatternPlayer`), every actuator with a `tick` method (`Ticked`) and the speaker's
   sound (`SoundPlayer`).

Patterns never block: a light is set each tick to the step of its pattern in force then (`Pattern.step_at`), so a
step shorter than the period is seen only if a tick falls in it; such a pattern is warned about once and counted in
`RunReport.quantised_patterns`. Ticks fall on a grid one `RunParams.period_ns` apart (100 ms by default), anchored at
the run's start (`next_deadline`). A tick that ends after the next deadline has overrun: the deadlines it passed are
skipped, never run late or twice, so the grid's phase is kept, and the overrun goes to `on_overrun` as an `Overrun`
(`run_robot` prints it to stderr by default). A run ends when `until()` returns True, when the next tick would be due
`max_ns` or more after its start, or on an exception. Both are checked as each tick ends, before the wait (and
`until()` again before the next tick), so the run ends as the tick that met them ends and its last command does not
stand for another period. However it ends, the drive is halted, every actuator with a `stop` method (`Stoppable`, such
as a pan head driven by speed) is stopped, the sound playing is cut and every light is written dark, even one its player
last wrote dark; an actuator without `stop` is left as last commanded. The halt latch stays set, so a later run starts
halted until its step returns `resume=True`. A halt, an actuator, a speaker or a light that fails, a Ctrl-C during the
halt included, neither stops the rest nor hides the error that ended the run: one exception is raised (an interrupt or
exit first, then the run's own error) and the others are added to it as notes.

On the virtual robot (the `virtual` extra), a step that drives ahead for 2 s while the LED on top blinks, then halts:

```python
import numpy as np

from rl_hardware.led import Led, Pattern
from rl_hardware.runtime import HardwareBundle, Outputs, Sensors, run_virtual
from rl_hardware.virtual import VirtualRobot
from rl_navigation.sim.layouts import generate_layout


class Creep:
    """Ahead at 0.1 m/s for 2 s, the LED blinking twice at the start, then a halt."""

    def __init__(self) -> None:
        self.start_ns: int | None = None

    def step(self, now_ns: int, sensors: Sensors) -> Outputs:
        if self.start_ns is None:
            self.start_ns = now_ns
            return Outputs(command=(0.1, 0.0), lights={"status": Pattern.blink(2.0, repeat=2)})
        if now_ns - self.start_ns >= 2_000_000_000:
            return Outputs(halt=True)
        return Outputs(command=(0.1, 0.0))  # sent every tick, so the watchdog stays fed


layout = generate_layout(np.random.default_rng(1))
with VirtualRobot(layout.arena, layout.start, seed=1) as robot:
    with Led.on_chip(robot.chip, robot.led_pins["status"], robot.clock) as led:
        bundle = HardwareBundle(drive=robot.drive, lights={"status": led})
        report = run_virtual(Creep(), bundle, robot, max_ns=3_000_000_000)  # 3 s of virtual time
    print(report.ticks, report.overruns, robot.drive.halted)  # 30 0 True
    print(robot.true_pose())
```

On the robot a step runs under `run_robot` on a bundle of the drivers. The drive ticks itself there, on its own
thread (`drive.start()`). `run_robot` turns `MOTOR_SIGNALS` into an exit for the run, as `exit_on_signals` does
(above, The Pi-Plates MOTORplate): Ctrl-C raises `KeyboardInterrupt`, and the others (`SIGTERM`, Ctrl-Z and Ctrl-\
among them) raise `SystemExit`, so Ctrl-Z ends the run with the motors stopped rather than suspending it with them
running. With the
wheels lifted (`MOT-2`), this creeps ahead for up to 60 s and, at its 50th tick, makes one tick slow on purpose, which
`run_robot` prints as an overrun (TESTING.md `RT-1`):

```python
import time

from rl_hardware.drive import DifferentialDrive
from rl_hardware.drive_config import load_drive_config
from rl_hardware.linux_gpio import MOTOR_SIGNALS, MonotonicClock, exit_on_signals
from rl_hardware.motor_guardian import guarded, started
from rl_hardware.orin_nano_motorplate import open_motorplate
from rl_hardware.runtime import HardwareBundle, Outputs, Sensors, run_robot


class Creep:
    """Ahead at 0.1 m/s; the 50th tick sleeps 0.25 s, which the run reports as an overrun."""

    def __init__(self) -> None:
        self.ticks = 0

    def step(self, now_ns: int, sensors: Sensors) -> Outputs:
        self.ticks += 1
        if self.ticks == 50:
            time.sleep(0.25)  # for the demonstration only: a step never waits
        return Outputs(command=(0.1, 0.0))


config = load_drive_config("robot.toml")  # the drive's settings file (Calibrating the drive)
clock = MonotonicClock()
with (
    exit_on_signals(MOTOR_SIGNALS),  # while the drive is opened; run_robot installs its own
    started(config.address) as guardian,
    guarded(lambda: open_motorplate(clock, address=config.address), guardian) as board,
    DifferentialDrive.on_board(
        board, config.left_channel, config.right_channel, clock, config.params
    ) as drive,
):
    drive.start()
    report = run_robot(Creep(), HardwareBundle(drive=drive), max_ns=60_000_000_000)
    print(report)  # RunReport(ticks=..., overruns=1, ...)
```

Each overrun prints a line such as `tick at 4227.196 s overran: 266.0 ms, 2 tick(s) skipped` (the tick's time on the
clock, which counts from the machine's start). Importing `rl_hardware.runtime` loads no SLAM, no planner and no
virtual robot (`tests/test_import_footprint.py`).

`rl_hardware.virtual.hardware.SimHardware` builds the virtual robot and its bundle in one call: the robot's drive, a
virtual lidar and encoders, and a driver for every sonar and LED by the model's names. Its drive settings are required,
the robot's own `DriveParams` (from its settings file, `load_drive_config(...).params`), so the virtual drive ramps at
the robot's `max_accel` rather than the 1.0 m/s² of the virtual robot's `DEFAULT_PARAMS`. `clock=PacedClock()` keeps
the simulation to the wall clock for a person watching; it counts from when it is made, so the build's time (loading
the MuJoCo model) counts as passed and the run's first moments are not paced. Run it with
`run_virtual(step, sim.bundle, sim.robot)`, or with `run_robot(step, sim.bundle, clock=sim.robot.clock)`: waiting on
the robot's clock runs the physics, so the same step gives the same run under either runner. Its bundle's speaker is
a `FakeSpeaker` on the robot's clock unless `speaker=` gives another (below, Playing a sound).

`rl_hardware.runtime.explore.ExploreStep` is a step that explores with SLAM and the frontier explorer
(`SlamExplorer`), built from a configured start pose and room size (`ExploreStepParams`), not from the simulator's
truth, so it runs unchanged on the robot. It keeps its own 100 ms grid whatever the runner's period, the period SLAM
and the follower are tuned for. It steps the explorer on the first tick at or after each grid time that brings a new
scan, adding up the wheels' travel of the ticks in between, and sends its last command every tick. While the drive is
halted it sends nothing and does not step, so the exploration's budgets wait. With no scan for `scan_timeout_ns`
(300 ms by default) it asks for a stop, and once the exploration has ended it asks for a stop every tick. It refuses a
drive watchdog under 200 ms. Exploring a seeded room on the virtual robot to the end:

```python
import numpy as np

from rl_hardware.runtime import RunParams, run_virtual
from rl_hardware.runtime.explore import ExploreStep, ExploreStepParams
from rl_hardware.virtual import DEFAULT_PARAMS
from rl_hardware.virtual.hardware import SimHardware
from rl_navigation.sim.layouts import generate_layout

layout = generate_layout(np.random.default_rng(1))
drive = DEFAULT_PARAMS  # on the robot's behalf: load_drive_config("robot.toml").params
with SimHardware.build(layout.arena, layout.start, drive, seed=1) as sim:
    step = ExploreStep.build(
        sim.lidar.sensor,
        sim.encoders.odometry,
        ExploreStepParams(  # what the robot is told: here the layout's start and size
            start_pose=tuple(float(value) for value in layout.start),
            arena_size=(layout.arena.width, layout.arena.height),
            robot_radius=sim.robot.geometry.footprint_radius,
            drive=drive,
        ),
    )
    report = run_virtual(
        step,
        sim.bundle,
        sim.robot,
        RunParams(),
        until=lambda: step.ended and sim.robot.drive.speeds == (0.0, 0.0),
        max_ns=600_000_000_000,  # 10 minutes of virtual time at most
    )
    print(step.status, step.steps, report.ticks)  # complete, then its explorer steps and ticks
```

The command line runs every mode through `rl_hardware.virtual.cli.run_arbitrated(sim, seconds, sources=...)`, which
puts the viewer's keys (`rl_hardware.virtual.keys.KeySource`, read from an `Inbox`) behind the command arbiter as its
user, with any other sources after them, and adds the sonar lines and the arbiter's. Its sources are the keys, voice
with `--voice`, then the task: `--explore` adds, as autonomy, the task executive over a SLAM session
(`rl_hardware.runtime.explore.SlamSession`, the step above's SLAM kept for the whole run), running its exploration and
then any `--go-to` legs, and the explorations a Reset or Insert adds (`rl_hardware.runtime.explore.exploring_events`,
the executive's `event_tasks`; the events are `rl_hardware.runtime.events.AtStart` and `ExploreAgain`, which the
command line posts from `VirtualRobot.on_reset` and the Insert key), and with `--voice` the tasks voice asks for
(`rl_hardware.virtual.voice.voice_tasks`, from voice's `Heard` events; Tasks by voice, below).
`rl_hardware.virtual.cli.explore` runs the exploration the same way from Python, without voice or legs. Without a
task the keys and voice are its only sources.
A robot with a step of its own, and parts beyond the virtual robot's, runs them in the same viewer, headless or recorded
with `rl_hardware.virtual.launch.launch_robot(assemble, params, ...)`:
[Running your robot's own step](external-robot-model.md#6-running-your-robots-own-step) has a complete example.
`exploring_session(sim, start, arena)` in `rl_hardware.virtual.explore` builds the session from a room's start pose
and size.
`rl_hardware.runtime.check_watchdog(watchdog_ns, params)` refuses a drive watchdog under two of the
runner's periods, the rule the command line holds every `--drive-config` to.

#### Playing a sound

A step plays a `Clip` with `Outputs(sound=clip)`, cuts the one playing with `Outputs(sound=Silence())` (from
`rl_hardware.runtime`) and leaves it alone with None, the default. A clip is 16-bit mono PCM at the speaker's rate:
make it before the run, with `tone_clip` (`(Hz, seconds)` notes, 0 Hz a rest), `load_clip(path, speaker.format)`,
which resamples a 16-bit WAV file to that rate, or `clip_from_samples` (all in `rl_hardware.audio.clips`). Playing
never blocks a tick. A speaker is a real one, through ALSA's `aplay` (The real speaker, below), or
`rl_hardware.audio.fake_speaker.FakeSpeaker`, which records each clip with its start and cut time. On the virtual robot
(the `virtual` extra), a chime on the first tick:

```python
import numpy as np

from rl_hardware.audio.clips import tone_clip
from rl_hardware.runtime import Outputs, Sensors, run_virtual
from rl_hardware.virtual import DEFAULT_PARAMS
from rl_hardware.virtual.hardware import SimHardware
from rl_navigation.sim.layouts import generate_layout


class Chime:
    """Two notes on the first tick, then nothing more: the clip plays on by itself."""

    def __init__(self, clip) -> None:
        self.clip = clip

    def step(self, now_ns: int, sensors: Sensors) -> Outputs:
        clip, self.clip = self.clip, None
        return Outputs(sound=clip)


layout = generate_layout(np.random.default_rng(1))
with SimHardware.build(layout.arena, layout.start, DEFAULT_PARAMS, seed=1) as sim:
    speaker = sim.bundle.speaker  # the FakeSpeaker
    chime = tone_clip(speaker.format, (880.0, 0.2), (0.0, 0.1), (660.0, 0.3))
    report = run_virtual(Chime(chime), sim.bundle, sim.robot, max_ns=2_000_000_000)
    played = speaker.played[0]
    print(played.clip.duration_ns, played.cut_ns)  # 600000000 None: played to its end
    # Sounding until the tick that found the clip over, then 0.5 s of tail.
    log = sim.bundle.sound_log
    print(log.covers(1_000_000_000), log.covers(1_500_000_000))  # True False
    print(report.sound_failures)  # 0
```

- `sound` asks once: a clip given every tick starts again every tick.
- The bundle's `sound_log` (a `SoundLog`) records when the speaker sounded: `covers(time_ns)` is True while a clip
  plays and for 500 ms after it. Only sounds sent through `Outputs.sound` are logged. Voice's listener ignores what it
  hears then, given the log (The robot's own sounds, under Voice commands, below).
- A speaker that fails (`SpeakerError`) never ends the run or halts the robot: it is counted in
  `RunReport.sound_failures` and warned about once. One still playing 1 s past its clip's length is cut and counted so.
- A clip in another format than the speaker's raises `ValueError`, which ends the run.
- Under a task executive, a tick in its safe state replaces its step's outputs, so that tick's sound is not played.
- A speaker that still says it plays after it was stopped (a process not reaped yet, or one that could not be killed)
  keeps the log open until it says it does not; one still saying so 1 s after the cut is counted as a failure, once.
- The runner cuts the sound when the run ends but does not close the speaker: its owner does.

#### The real speaker (aplay)

`rl_hardware.audio.aplay_speaker.AplaySpeaker(device)` plays each clip through ALSA's `aplay` (the `alsa-utils`
package) as a child process fed from a pipe: Linux only, no extra and no audio library. A robot with a speaker puts it
in its bundle (`HardwareBundle(..., speaker=speaker)`) and closes it after the run. Name a `plughw:CARD,DEV` device
(`aplay -l` lists the cards and their devices): the plug layer converts the clip's rate to one the card plays, where a
`hw:` device that cannot do it is refused ("rate is not accurate").

```python
import time

from rl_hardware.audio.aplay_speaker import AplaySpeaker
from rl_hardware.audio.clips import tone_clip

with AplaySpeaker("plughw:1,0") as speaker:  # the card and device of aplay -l
    for seconds in (1.0, 0.05):
        clip = tone_clip(speaker.format, (880.0, seconds))
        started = time.monotonic()
        speaker.play(clip)
        returned = time.monotonic()
        while speaker.poll():
            time.sleep(0.05)
        print(
            f"{seconds} s: play() {(returned - started) * 1000:.1f} ms, done in {time.monotonic() - started:.2f} s"
        )

    speaker.play(tone_clip(speaker.format, (440.0, 3.0)))
    time.sleep(1.0)
    started = time.monotonic()
    speaker.stop()
    print(f"cut: stop() {(time.monotonic() - started) * 1000:.1f} ms")
```

- **Opening** plays 10 ms of silence and waits for it (`timeout_ns`, 2 s), so a missing or busy device raises
  `SpeakerError`, with aplay's message, before the robot runs.
- **The process.** aplay is run by its absolute path from an argument list, never a shell, with the device as one
  `--device=NAME` argument and `LC_ALL=C`; one found only through a relative PATH entry is refused.
- **Device names.** ALSA reads a name as configuration, in which its `file` and `tee` plugins write files and run
  commands, so only `default`, `sysdefault`, `hw`, `plughw`, `dmix`, `dsnoop` and `front` are taken, alone or with
  plain arguments (`plughw:1,0`, `plughw:CARD=Device,DEV=0`). A name of your own from `.asoundrc` is refused.
- **Never blocks a tick.** `play()` starts the process and writes what the pipe takes; `poll()` writes the rest and
  says True until aplay has ended, after the card has played the clip out. A cut (`stop()`, or a new clip) kills the
  process, which drops the audio ALSA holds, and waits 20 ms at most; a process not dead by then counts as playing
  until a later `poll()` reaps it. `close()` terminates what is left, waits 0.5 s, kills and reaps it.
- **Failures** (aplay ending with an error, the speaker unplugged, a broken pipe) raise `SpeakerError` with aplay's
  last messages; under the runner they are counted and warned about, and the run goes on.

A robot that also listens keeps its own sounds out (The robot's own sounds, under Voice commands). Outside the runner,
with a USB microphone, the `voice` extra and the model (Speech recognition with Vosk): a clip that says "robot forward"
is recorded as ignored, then a 10 s tone plays, during which a spoken "stop" halts.

```python
import os
import time

from rl_hardware.audio.aplay_speaker import AplaySpeaker
from rl_hardware.audio.arecord_microphone import ArecordMicrophone
from rl_hardware.audio.clips import load_clip, tone_clip
from rl_hardware.audio.speaker import SoundLog
from rl_hardware.linux_gpio import MonotonicClock
from rl_hardware.runtime import SoundPlayer
from rl_hardware.runtime.contract import Inbox
from rl_hardware.voice.events import Heard
from rl_hardware.voice.listener import VoiceListener, start_listening
from rl_hardware.voice.vosk_recognizer import open_vosk


class NoDrive:
    def halt(self) -> None:
        print("halt")


clock, log, inbox = MonotonicClock(), SoundLog(), Inbox()
recognizer = open_vosk(os.environ["RL_VOSK_MODEL"])
with AplaySpeaker("plughw:1,0") as speaker:
    player = SoundPlayer(speaker, log)
    said = load_clip("robot_forward__01.wav", speaker.format)  # a recorded command
    sounds = [(1.0, said), (6.0, tone_clip(speaker.format, (440.0, 10.0)))]
    listener = VoiceListener(NoDrive(), clock, post=inbox.post, own_sound=log.covers)
    listening = start_listening(ArecordMicrophone("plughw:2,0", clock=clock), recognizer, listener)
    started = clock.now_ns()
    while listening.alive and clock.now_ns() < started + 20_000_000_000:
        if sounds and clock.now_ns() >= started + sounds[0][0] * 1e9:
            player.start(sounds.pop(0)[1], clock.now_ns())
        player.tick(clock.now_ns())
        for event in inbox.drain():
            if isinstance(event, Heard):
                print(event.transcript.text, "-", event.intent, event.reason)
        time.sleep(0.05)
    print("listener stopped" if listening.stop() else "listener still running", listening.error)
```

#### The command arbiter: several sources, one drive

`rl_hardware.runtime.arbiter.ArbiterStep` is a step over named sources, each a step of its own with a `Priority`
(`AUTONOMY`, `USER`, `REFLEX`). Every tick it steps each source, reads its `Outputs` as a request (a `command` asks for
the drive this tick, `halt` is a stop, `resume` asks for a resume), and only its own halt, resume and command reach the
drive; the sources' lights, actuators and sounds pass through (of the sounds asked in a tick, the last source's
wins).

- **A stop wins**, from any source, on its tick, whatever else was asked for then. It holds until its own source or
  one of higher priority resumes: the keys lift the explorer's stop, not one of equal rank, and a refused resume
  lifts no other source's stop, only withdrawing its own (its refusal says so). A halt the arbiter did not order
  (a direct `drive.halt()`, a run that starts halted) holds as `"drive"`'s, which any user lifts; it is seen only
  while no stop holds, since the drive's latch cannot show a second halt. A source that halts the drive itself
  rather than wait for a tick (voice, later) posts its stop to the `Inbox` first: the runner reads the latch after
  the sensors and drains the inbox last, so that halt comes with its stop and holds as that source's, which a user
  of equal rank cannot lift.
- **The drive** goes to the highest priority asking for it, held while the source keeps asking; silence hands it
  back. At equal priority it changes hands only when a source starts asking or changes its command, and the source
  that lost it so forfeits it: asking the same again does not take it back, even once the other lets go, until it
  asks anew. A holder that changed its own command on that tick does not forfeit: its new command takes the drive
  once the other lets go. Nobody asking sends `(0, 0)`, which feeds the watchdog.
- **Every change is recorded**: `arbiter.decisions()` returns the `Decision`s since its last call (time, source,
  `"drive"`, `"stop"` or `"resume"`, `Outcome` and reason), each refusal once for a run of it, and a stop that still
  holds is not recorded again while the drive is halted; `rl_hardware.runtime.arbiter.decision_line(decision)`
  writes one as the command line prints it.

```python
from rl_hardware.runtime import ArbiterStep, Outputs, Priority, Sensors


class Constant:
    def __init__(self, command):
        self.command = command

    def step(self, now_ns, sensors):
        return Outputs(command=self.command)


arbitrated = ArbiterStep(
    {
        "user": (Priority.USER, Constant(None)),  # asks for nothing: the explorer drives
        "explore": (Priority.AUTONOMY, Constant((0.2, 0.0))),
    }
)
print(arbitrated.step(0, Sensors()))
# Outputs(command=(0.2, 0.0), halt=False, resume=False, lights={}, actuators={}, sound=None)
print(arbitrated.arbiter.decisions())
# (Decision(time_ns=0, source='explore', kind='drive', outcome=<Outcome.ACCEPTED: 'accepted'>,
#           reason='took the drive'),)
```

### Voice commands

`rl_hardware.voice` turns a speech recogniser's transcripts into commands for the drive and a light. The recogniser is a
seam, `SpeechRecognizer`, with Vosk behind it on the robot and a scripted stand-in for tests (both below). A microphone
is a real one through ALSA's `arecord` or a virtual one (both below): `rl_hardware.audio.microphone` is the interface
they implement, blocking reads of 16-bit mono PCM frames (16 kHz and 320-sample, 20 ms frames by default, the drive's
control period) with their capture times on a clock. `rl_hardware.voice.listener.listen(mic, recognizer, listener)`
reads a frame, gives it to the recogniser and hands each transcript to a `VoiceListener`, which halts the drive on a
stop word and posts what it heard to the robot's loop. There a `VoiceSource`, a source of the command arbiter, leases,
resumes and lights: only the runner drives (Voice through the command arbiter, below).

The grammar (`rl_hardware.voice.intents.parse_intent`) is a closed table of phrases after a wake word, `robot` by
default (`VoiceSettings(wake_word=...)`). The wake word is required: it must name at least one word and hold no
stop word (`VoiceSettings` refuses None, an empty one and `robot stop`). A phrase with extra words, or anything else,
is no command:

| Say | Does |
| :--- | :--- |
| `robot forward` (`go forward`, `ahead`) / `robot back` (`backward`, `go back`, `reverse`) | Drive at 0.2 m/s for up to 3 s |
| `robot turn left` (`left`) / `robot turn right` (`right`) | Turn on the spot at π/4 rad/s for up to 2 s, about a quarter turn |
| `robot lights on` / `robot lights off` (`light on`, `turn on the lights`, `turn the lights on`, ...) | Switch the light |
| `robot resume` | Lift voice's stop, or the listener's failure halt once voice has recovered; the robot stays still until the next move |
| `stop`, `halt` or `freeze`, anywhere in an utterance, without the wake word | Halt as soon as it is heard (`DifferentialDrive.halt()`) |
| `robot go to <place>`, `robot go home` (`go to start`), `robot explore` (`explore again`) | Only when a task list listens, on the virtual robot's `--explore` or `--map` with `--voice`: replace the running task (Tasks by voice, below); otherwise no command |

How each transcript becomes a command (the defaults of `VoiceSettings`):

```mermaid
flowchart TD
    MIC["Microphone frames: 16-bit PCM, 20 ms each"] --> REC["Speech recogniser (SpeechRecognizer)"]
    REC --> T["Transcript: text, final or partial, confidence"]

    T --> S{"A stop word anywhere? ('stop', 'halt', 'freeze')"}
    S -- yes --> HALT["Halt as soon as heard: any confidence, partial too, no wake word"]
    HALT --> HALTED["The listener posts a VoiceHalt, then drive.halt() sets the latch"]
    HALTED --> HOLD["Next tick: VoiceSource asks for a halt, which the arbiter holds as voice's"]

    S -- no --> F{"Final transcript?"}
    F -- no --> IGN1["Ignored: partial"]
    F -- yes --> O{"Robot sounding when the words ended?"}
    O -- yes --> IGN5["Ignored: the robot's own sound"]
    O -- no --> C{"Confidence at least 0.6?"}
    C -- no --> IGN2["Ignored: not confident enough"]
    C -- yes --> W{"Starts with the wake word 'robot'?"}
    W -- no --> IGN3["Ignored: no command"]
    W -- yes --> P{"The rest is exactly one phrase?"}
    P -- no --> IGN3

    P -- "forward, go forward, ahead" --> FWD["Forward: v = 0.2 m/s, lease 3 s"]
    P -- "back, backward, go back, reverse" --> BACK["Back: v = -0.2 m/s, lease 3 s"]
    P -- "turn left, left" --> LEFT["Turn left on the spot: omega = pi/4 rad/s, lease 2 s"]
    P -- "turn right, right" --> RIGHT["Turn right on the spot: omega = -pi/4 rad/s, lease 2 s"]
    P -- "lights on, light on, turn on the lights, turn the lights on" --> LON["Light on"]
    P -- "lights off, light off, turn off the lights, turn the lights off" --> LOFF["Light off"]
    P -- "resume" --> RES["Ask the arbiter for a resume: it lifts voice's stop or the drive's halt"]

    FWD & BACK & LEFT & RIGHT --> HQ{"Drive halted?"}
    HQ -- yes --> IGN4["Ignored: say 'robot resume' first"]
    HQ -- no --> DRIVE["Ask the arbiter for (v, omega) every 50 ms tick while the lease lasts"]
    DRIVE --> EXP["Lease over: voice falls silent, the arbiter sends (0, 0) or hands the drive on"]

    subgraph LOOP["The listener halts the drive once for a run of failures"]
        G1["a frame more than 250 ms old"]
        G2["lost audio (an overrun)"]
        G3["a microphone or recogniser error"]
        G4["a frame timed on another clock"]
        G5["no frame done for 250 ms (its watch)"]
    end
```

The rules keep the stop independent of the speech model:

- **A stop is believed; a move must convince.** A stop word halts the drive from any transcript: a partial one, which
  may come before the utterance has ended, at any confidence. A move, a resume or the lights need a final transcript
  with a confidence of at least 0.6 (`min_confidence`; one with no confidence only with `allow_unscored=True`), the
  wake word and an exact phrase. A spoken stop is **not instant**: it acts when the recogniser reports it, with Vosk up
  to about 1 s after the word (Speech recognition with Vosk, below).
- **A voice command is leased.** A move lasts 3 s (`move_lease_ns`), a turn 2 s (`turn_lease_ns`), from the tick that
  takes it; then voice falls silent and the arbiter sends `(0, 0)` or hands the drive to another source that asks: at
  most 0.6 m per command, however badly the model hears a later "stop". Neither lease may be set above 3 s
  (`MAX_LEASE_NS`).
- **A listener that falls behind halts, once.** The runner, not voice, feeds the drive's watchdog every tick, so the
  watchdog guards the loop, not the recogniser. The listener halts the drive when it is more than 250 ms behind the
  microphone (`max_lag_ns`), on audio lost to an overrun, on an error from the microphone or the recogniser, and on a
  frame timed on another clock than its own (its lag cannot be measured); only the first of a run of failures halts,
  and the run ends after 1 s (`recover_ns`) heard whole and in time. On the robot a watch halts it when no frame is
  done for 250 ms, and voice's lease ends once the listener's newest time is older than that, so a recogniser that
  hangs stops the wheels within about 0.3 s at a 50 ms tick.
- **Each stop is held as its source's.** The arbiter holds a spoken stop as voice's: only `robot resume` or a source of
  higher priority lifts it, not the keys, which share voice's rank. A failure's halt, and any halt the arbiter did not
  order (a `halt()` call outside it, a run that starts halted), is held as the drive's, which any user lifts: the keys'
  Home, or voice's `robot resume` once voice has recovered. `robot resume` cannot lift another source's stop: a
  refused resume only withdraws voice's own (The command arbiter, above).

The stop words are `stop`, `halt` and `freeze` by default; `VoiceSettings(stop_words=...)` replaces them: single
lower-case words, at least one, none of them a word of the wake word or of a command phrase (`back` would halt
`robot back`), and not `unk` (Vosk hears noise as `[unk]`); with places (`VoiceSettings(places=...)`, below), none a
word of a task phrase either (`go`, `to`, `home`, `start`, `explore`, `again`: `home` would make "robot go home" a
stop). `VoiceSettings.intent_of(transcript)` says what voice acts
on a transcript as, whatever the drive's state; the listener decides by it. `rl_hardware.voice.settings` holds
`VoiceSettings` and `MAX_LEASE_NS`, and `place_name_problem` and `place_problems`, which say why voice cannot take a
place name.

The drive's watchdog and `halt()` (a physical stop button, a planner) remain the safety path. `VoiceSource.events`
records what was done and why (the demos in Voice through the command arbiter, below).

`ScriptedRecognizer` (`rl_hardware.voice.fake_speech`) returns a list of transcripts as the frames reach their times
and records the frames it was given; with `delay_ns` it stands in for a slow model.
`intents.grammar_words(wake_word, stop_words, places=None)` lists every word the grammar uses with that wake word,
those stop words and those places (the task phrases' words, `intents.TASK_WORDS`, and each place's words, only with
places), for a recogniser that can be limited to a word list (`intents.VOCABULARY` is it with the defaults);
`VoiceSettings.vocabulary` is it for the settings, and Vosk's grammar is taken from it.

#### The robot's own sounds

A robot with a speaker hears itself. Make its listener with the bundle's record of when it sounded, so that what it
plays is not taken as a command:

```python
listener = VoiceListener(drive, clock, post=inbox.post, own_sound=bundle.sound_log.covers)
```

- **What is ignored.** A final transcript whose words ended while the robot was sounding, or within the tail after it
  (500 ms; `SoundLog(tail_ns=...)`), is posted with no intent, `heard while the robot was playing a sound`, and
  `VoiceSource` records it as ignored: a move, a resume, the lights, a task or a phrase that is no command.
- **A stop always counts**, whatever is playing. So a phrase of the robot's own that holds a stop word halts the robot,
  under voice's stop: keep stop words out of the robot's clips.
- **When the words ended** (`Transcript.speech_end_ns`) is what is judged, not when the recogniser returned them, which
  with Vosk is up to a second later: a command finished before a sound starts still counts. A transcript with no
  speech end is judged by when it was returned.
- **Without `own_sound` nothing is ignored**, with no warning.
- **What is not covered.** Only sounds sent through `Outputs.sound` are logged, not a direct `speaker.play`. A clip
  sent every tick restarts every tick and keeps voice ignoring everything but a stop, as does a speaker that fails on
  every clip for as long as clips keep being sent. There is no echo cancellation: a command said over the robot's
  sound is ignored too, and must be said again.

On the virtual robot (the `virtual` extra, no display or microphone) a scripted command said during a tone is ignored
and the same one after it drives:

```python
import numpy as np

from rl_hardware.audio.clips import tone_clip
from rl_hardware.runtime import Inbox, Outputs, Sensors, run_virtual
from rl_hardware.runtime.arbiter import ArbiterStep, Priority
from rl_hardware.virtual import DEFAULT_PARAMS
from rl_hardware.virtual.hardware import SimHardware
from rl_hardware.virtual.voice import speaking
from rl_hardware.voice.speech import Transcript
from rl_navigation.sim.layouts import generate_layout


class Chime:
    """A two second tone on the first tick."""

    def __init__(self, clip) -> None:
        self.clip = clip

    def step(self, now_ns: int, sensors: Sensors) -> Outputs:
        clip, self.clip = self.clip, None
        return Outputs(sound=clip)


S = 1_000_000_000
said = [  # (what the recogniser returns, when it returns it, from the run's start)
    Transcript("robot forward", 0.9, True, 1 * S),  # during the tone
    Transcript("robot forward", 0.9, True, 3 * S),  # after its tail
]
layout = generate_layout(np.random.default_rng(1))
with SimHardware.build(layout.arena, layout.start, DEFAULT_PARAMS, seed=1) as sim:
    inbox = Inbox()
    voice = speaking(sim.robot, inbox, said, own_sound=sim.bundle.sound_log.covers)
    chime = Chime(tone_clip(sim.bundle.speaker.format, (440.0, 2.0)))
    step = ArbiterStep(
        {"chime": (Priority.AUTONOMY, chime), "voice": (Priority.USER, voice.source)}
    )
    run_virtual(step, sim.bundle, voice.world, inbox=inbox, max_ns=4 * S)
    for event in voice.source.events:
        print(f"{event.time_ns / S:.2f} s  {event.action.value} - {event.reason}")
```

```text
1.00 s  ignore - heard while the robot was playing a sound
3.00 s  move - forward for 3 s
```

#### Speaking to the virtual robot

`rl_hardware.audio.virtual_microphone.VirtualMicrophone` is a `Microphone` on a clock, the virtual robot's included.
Its stream starts when it is made and is silence until something plays: `play(clip, at_ns=None)` places float samples
(full scale [-1, 1), at the microphone's sample rate) on the stream's timeline, now by default, and clips that overlap
add up. A read of 320 samples covers the next 20 ms of the stream and sleeps the clock until its last sample is heard,
so on the virtual robot each read steps the physics 10 times and ticks the drive once, as a sonar's measurement does:
read it from your own loop, never from an action scheduled on the clock. A reader that falls behind gets the buffered
audio at once; more than `buffer_ns` behind (1 s by default) the oldest audio is lost and the next frame's `dropped`
counts it, which the listener treats as a failure, a halt. A mix louder than full scale saturates, as an ADC does, and
`clipped` counts the samples. `rl_hardware.audio.pcm` has the conversions (`samples`, `to_float`, `to_pcm`) and test
signals (`tone`, `white_noise`, `mix`); recorded clips are played from WAV files (WAV clips, below).

`MotorNoise(speeds, rng)` is the noise of the robot's own motors, added to every frame: a hum at 400 Hz per m/s of each
wheel's speed, four harmonics (the fundamental included) falling as 1/h, and a hiss that grows with the wheels' mean
speed. It reads the speeds once per frame, `VirtualRobot.wheel_rim_speeds()` on the virtual robot (the wheels' rim
speeds from the physics), and is silent at rest. A frame read late from the buffer gets the speeds at the time it is
read, not at the time it was captured. **Its gains are placeholders**, chosen to be heard over silence, not measured:
they will be replaced by a recording of the real motors. Its random stream comes from `VirtualRobot.spawn_rng()`, a new
stream from the robot's seed each call; the sonars' streams are spawned first, so they are the same as without it.

The recogniser is still scripted, so the audio is measured, not understood: in the demo of Voice through the command
arbiter, below, the robot hears "robot lights on", then "robot forward", and halts on an unsure, partial "stop",
with its motors' noise in every frame. `TESTING.md` `VOICE-1b` is the procedure; `python -m rl_hardware.virtual
--voice FILE` speaks a script of phrases to the virtual robot from its command line (Voice on the virtual robot's
command line, below).

#### Voice through the command arbiter

Voice is a source of the command arbiter (The command arbiter, above), so it shares the robot with the keys, a planner
or the explorer, and `python -m rl_hardware.voice listen` runs it so (The voice tool, below), as does the virtual
robot's `--voice` (Voice on the virtual robot's command line, below). The listen side decides and the robot's loop
drives:

- **`rl_hardware.voice.listener.VoiceListener(drive, clock, settings, post=inbox.post)`** applies rule 1 unchanged
  (`VoiceSettings.intent_of`) and posts `rl_hardware.voice.events` to the run's `Inbox`. On every stop word heard it
  posts a `VoiceHalt` and **then** halts the drive itself, without waiting for a tick: the runner reads the latch before
  it drains the inbox, so the halt comes with its stop. The drive halts as soon as the stop is heard, but a halt can
  still be undone for at most one tick: one that lands between a tick's drain and a resume decided on that tick (a keys
  Home lifting the explorer's stop, say) is lifted by that resume, and the next tick drains the stop and halts again.
  A failure's halt undone so is not made again (the trade-offs, below).
  **Its own failures are not stops** (the maintainer's decisions, 2026-12-23): lag, lost audio, an error, a frame on
  another clock or no frame done for `max_lag_ns` (a deaf listener) posts a `VoiceFault` each time, and only the first
  of a run of them halts the drive (posted first). The run ends, and voice counts as **recovered**, only after
  `recover_ns` (1 s) of frames heard whole and in time, so a listener hovering at `max_lag_ns` halts once, not on every
  other frame. No source asks for that halt, so the arbiter holds it as the drive's (`drive stop accepted: halted
  outside the arbiter`): the keys' Home lifts it and the keys drive on while voice still fails, where a spoken stop
  holds as voice's. While it is failing, a resume or a move it hears is posted with no intent (`heard while the listener
  is failing`), after the frame's failure, so nothing voice heard can lift the halt, whatever tick drains what; once
  it has recovered, voice's own "robot resume" lifts it, as the keys' Home does. A stop and the lights still count.
  Every other final transcript is a `Heard`, with its intent or why there is none, and each frame ends with a
  `Listened`. Its drive is a `motors.Halts`: it can only halt it.
- **`listen(mic, recognizer, listener)`** is one frame. On the robot
  `start_listening(mic, recognizer, listener, reopen=...)` runs it on a daemon thread that owns the microphone from then
  on (open the first one before, so a device error comes first), reopens it after lost audio and closes it when it ends;
  its error, a failure (a halt, unless the listener was failing already), is posted as a `ListenFailed`, which does
  not end the run: the other sources go on. A second thread, its watch, checks every `watch_s` (50 ms) that a frame was
  done within `max_lag_ns` (`VoiceListener.check_listening`), so a listener stuck in its recogniser or its microphone
  halts the drive once (`not listening: no frame in N ms`), whoever drives it; a halt that fails there is posted as a
  `ListenFailed` too, and the thread ends after its frame. `Listening.stop()` asks both to end and
  joins them with a timeout (2 s by default), returning whether both ended: a thread stuck in the recogniser is left
  as a daemon. A run with voice alone passes `until=lambda: not listening.alive` to the runner, so it ends with the
  thread. After the run, call `stop()`, check `listening.error` (a run that has ended no longer drains its
  `ListenFailed`), and treat `False` as a thread still running with its microphone open. On the virtual robot and in
  tests a thread cannot share the virtual clock, so the runner's wait listens: `listening_world(robot, mic, recognizer,
  listener)` for `run_virtual`, `listening_clock(clock, ...)` for `run_robot`. Both hear only the frames that end by the
  wait's deadline and then wait out the rest, so the ticks stay on their grid. Given `reopen=`, `listening_clock` too
  opens a new microphone after lost audio, and the caller closes the microphones; `listening_world` keeps its virtual
  microphone.
- **`rl_hardware.voice.source.VoiceSource(settings, light=None, start_halted=False, stale_ns=None)`** is the loop's
  step, at user priority in an `ArbiterStep`. Each tick it folds its events in order into one request. **A stop in the
  tick wins, whatever the order**: it asks for a halt, even when the drive is already halted, so the arbiter holds the
  stop as voice's, which only "robot resume" or a source of higher priority lifts; a resume or a move heard in the same
  tick is ignored (`a stop heard in the same tick`). A `VoiceFault` asks for nothing, but ends the lease, records the
  halt if the listener made one, and makes a resume or a move in its tick ignored (`the listener failing in the same
  tick`); a spoken stop after a failure's halt is recorded too, as it holds where the failure's halt did not. With
  `start_halted`, the first tick asks for a halt as well, and a resume or a move on it is ignored as `not
  started`. A resume asks for one; a move starts a lease from the tick's time and asks for its command every tick until
  it ends (`lease over`), then falls silent and the arbiter sends `(0, 0)` or hands the drive on; the lights switch the
  bundle's light named `light`. A halt from any source ends the lease. **A lease whose listener falls silent ends:**
  when the newest of the listener's times (a frame's end, a transcript, a stop) is more than `stale_ns` (`max_lag_ns`,
  250 ms) old, it falls silent (`voice not listening: recognition N ms behind`), once. It asks for no halt, which would
  hold as voice's and halt the keys holding the drive: the arbiter hands the drive on or sends `(0, 0)`. A
  `ListenFailed` ends the lease and is recorded (`voice not listening: <error>`); the run goes on for the other sources,
  and the caller reads the error from `Listening.error`. `VoiceSource.events` records what was done, at the listener's
  time for what was heard.

The trade-offs, accepted with the maintainer's decisions of 2026-12-23:

- While the keys drive over a failing listener, a spoken stop reaches the drive late by the lag, or not at all if its
  audio was lost.
- A listener failure that starts while the keys hold the drive halts them once; their Home lifts it.
- A stale lease is not a halt: the arbiter's `(0, 0)` ramps the drive down, about v²/(2·`max_accel`) further than a halt
  would stop it, or a lower source that asks takes the drive. A hung recogniser thus starts to stop the robot after
  `stale_ns` plus at most one tick: 0.2 m/s for 300 ms with a 50 ms tick, then a 2 cm ramp at the virtual robot's
  `max_accel` of 1 m/s². On the robot the listener's watch also halts the drive once when no frame is done within
  `max_lag_ns`, whoever drives.
- A run of failures halts once and ends only after 1 s heard in time: a listener hovering at `max_lag_ns` does not halt
  the keys again and again, and a new failure within that second halts nothing.
- Voice's own "robot resume" lifts a failure's halt once voice has recovered; the keys' Home lifts it at any time.
- A halt that lands between a tick's drain and a resume decided on that tick is lifted by that resume. A spoken stop is
  drained on the next tick and halts again; a failure's halt is not made again, as its fault asks for nothing.

The order of a stop, from the listener to the drive:

```mermaid
sequenceDiagram
    participant L as VoiceListener (its thread or the runner's wait)
    participant I as Inbox
    participant D as Drive
    participant R as Runner
    participant A as ArbiterStep
    participant V as VoiceSource

    L->>I: post(VoiceHalt)
    L->>D: halt(): the latch is set at once
    R->>D: read the sensors, then the latch (drive_halted)
    R->>I: drain: the VoiceHalt, with the halt it explains
    R->>A: step(now, sensors with the events)
    A->>V: step(now, sensors)
    V-->>A: a halt asked (a stop in the tick wins)
    A->>D: halt, held as voice's (user)
```

The virtual robot's demo (Speaking to the virtual robot, above), at a 50 ms tick, with the listener in the runner's
wait (`tests/test_virtual_robot_voice.py` runs the same and checks it; it needs the `virtual` extra):

```python
import numpy as np

from rl_hardware.audio.virtual_microphone import MotorNoise, VirtualMicrophone
from rl_hardware.led import Led
from rl_hardware.runtime import HardwareBundle, Inbox, RunParams, run_virtual
from rl_hardware.runtime.arbiter import ArbiterStep, Priority, decision_line
from rl_hardware.virtual import VirtualRobot
from rl_hardware.voice.fake_speech import ScriptedRecognizer
from rl_hardware.voice.listener import VoiceListener, listening_world
from rl_hardware.voice.source import VoiceSource
from rl_hardware.voice.speech import Transcript
from rl_navigation.sim.geometry import Arena

MS = 1_000_000
script = [
    Transcript("robot lights on", 0.9, True, 500 * MS),
    Transcript("robot forward", 0.9, True, 1000 * MS),
    Transcript("stop", 0.3, False, 2500 * MS),  # a partial, unsure stop
]
with VirtualRobot(Arena(3.0, 3.0), np.array([1.0, 1.5, 0.0]), seed=3) as robot:
    led = Led.on_chip(robot.chip, robot.led_pins["status"], robot.clock)
    noise = MotorNoise(robot.wheel_rim_speeds, robot.spawn_rng())  # placeholder gains
    mic = VirtualMicrophone(robot.clock, noise=noise)
    inbox = Inbox()
    listener = VoiceListener(robot.drive, robot.clock, post=inbox.post)  # posts, halts on a stop
    voice = VoiceSource(light="status")  # leases, resumes and lights, through the arbiter
    step = ArbiterStep({"voice": (Priority.USER, voice)})
    run_virtual(
        step,
        HardwareBundle(drive=robot.drive, lights={"status": led}),
        listening_world(robot, mic, ScriptedRecognizer(script), listener),  # hears in the wait
        RunParams(period_ns=50 * MS),
        inbox=inbox,
        max_ns=4000 * MS,
    )
    for event in voice.events:
        print(f"{event.time_ns / 1e9:.2f} s  {event.action.value} - {event.reason}")
    for decision in step.arbiter.decisions():
        print(decision_line(decision))
    x, y, theta = robot.true_pose()
    print(f"pose at {robot.clock.now_ns() / 1e9:.2f} s: x {x:.3f} m, y {y:.3f} m")
```

```text
0.50 s  lights - on
1.00 s  move - forward for 3 s
2.50 s  halt - stop heard
   1.00 s  voice drive accepted: took the drive
   2.50 s  voice stop accepted: halted
   2.50 s  voice drive ended: stopped by voice
pose at 3.95 s: x 1.284 m, y 1.500 m
```

The move is taken on the tick at its time, and the stop halts the drive within the frame that holds it. The runner
halts the drive and darkens the light as the run ends. Without the stop line the drive is still leased when the run
ends: the last tick is at 3.95 s and the output ends with
`voice drive accepted: took the drive` and `pose at 3.95 s: x 1.567 m, y 1.500 m`. With `max_ns=4050 * MS` the run
has a tick at 4 s, and the lease ends the move there: `4.00 s  lease_end - lease over`, then `4.00 s  voice drive
ended: stopped sending` and `pose at 4.00 s: x 1.577 m, y 1.500 m`. With a recogniser that takes 30 ms per 20 ms frame
(`ScriptedRecognizer(script, clock=robot.clock, delay_ns=30 * MS)`), the listener halts the drive for its lag first
and the robot never moves:

```text
0.64 s  halt - recognition 260 ms behind the microphone
0.84 s  lights - on
1.68 s  ignore - heard while the listener is failing
3.51 s  halt - stop heard
   0.65 s  drive stop accepted: halted outside the arbiter
   3.51 s  voice stop accepted: already halted
pose at 3.95 s: x 1.000 m, y 1.500 m
```

The arbiter holds the lag halt as the drive's, from the next tick: a keys' Home would lift it. The lights still switch,
at the time the slow listener heard them. The listener reports a failure on every frame while it lags, for lost audio
too once it is more than the microphone's 1 s buffer behind, but halts only for the first; the move, heard at 1.68 s
while it fails, is posted with no intent, so it is ignored. The stop, heard at 3.51 s, is spoken: it holds as voice's,
and only "robot resume" lifts it, so it is recorded although the drive was already halted.

#### Voice on the virtual robot's command line (--voice)

`python -m rl_hardware.virtual --voice FILE` speaks a voice script to the virtual robot (`rl_hardware.virtual.voice`):
a scripted recogniser returns each phrase at its time, voice's listener hears it through the virtual microphone in the
runner's wait, and voice's step is a source of the command arbiter beside the keys and the task. It needs no
microphone, model or display. One phrase per line:

```text
# <seconds> <phrase> [@<confidence>] [@partial] [# caption]    blank lines and lines starting with # are skipped
0.5  robot lights on
1    robot forward          # a comment is the recording's caption
2.5  stop @0.3 @partial     # an unsure, partial stop still halts
7.5  robot forward @0.4     # under the gate's 0.6: not confident enough
```

A phrase's time is when the recogniser returns it, from the run's start, as a key's time is when it is pressed; not
when the speech started (Vosk returns a final 0.7 to 1.0 s after the speech ends). A line has no speech end, so the
echo gate (The robot's own sounds, above) judges it at its time. The options come after the phrase: a
number from 0 to 1 is the confidence (0.9 without one), and `@partial` makes it a partial transcript. A phrase is free
text, read with the default settings (the wake word "robot"; Voice commands, above), so a misspelt command prints
`ignore    no command`. A line is refused, naming its number, for a time a key script would refuse, no phrase, an
unknown option, a confidence outside 0 to 1, a second confidence or `@partial` twice; a phrase later than `--seconds`,
a file that cannot be read and one that is not UTF-8 are refused too, each with exit status 2 before the robot starts.
So is a phrase acted on after the run's last tick (below): that tick is due before `--seconds` (`--demo`'s 19.5 s
included), at 5.9 s in a 6 s run, and the world runs on to `--seconds` without voice, so `5.95 stop` in a 6 s run is
refused with `a phrase at 5.95 s is acted on at 6 s, after the run's last tick at 5.9 s.`

The microphone starts with the run, so its 20 ms frames end on the 100 ms ticks. A phrase is heard with the first frame
that ends at or after its time, and acted on at the next tick at or after that:

| Phrase at | Heard | Acted on | What happens |
| :--- | :--- | :--- | :--- |
| 1.00 s | 1.00 s | 1.00 s | The forward lease runs from 1.00 to 4.00 s |
| 1.05 s | 1.06 s | 1.10 s | The lease runs from 1.10 to 4.10 s |
| "stop" at 5.03 s | 5.04 s | 5.10 s | The listener halts the drive at 5.04 s; `voice stop accepted: halted` at 5.10 s |
| "stop" at 5.03 s, "robot resume" at 5.07 s | 5.04 s, 5.08 s | 5.10 s | `ignore    a stop heard in the same tick`: the stop holds |

So a move starts at most 100 ms after its time, and a stop halts the wheels within 20 ms of its time, without waiting
for a tick.

The arbiter's sources are, in order, the keys and voice at user priority, then the task (`--explore`'s explorer or
`--go-to`'s go-to) at autonomy's. Holds are per source: voice's stop holds until "robot resume", and the keys' Home
cannot lift it (`keys resume refused: held by voice (user)`). At equal priority the later source takes the drive when
both start asking or change on one tick, so voice wins a tie with the keys in the same tick (the maintainer's
decision, 2026-12-23); otherwise the newer command takes the drive, and a lease taken over is forfeited (`voice drive
refused: forfeited to keys: a new command takes it back`): it does not drive again, a new phrase does. "Lights on" and
"lights off" switch the robot's first LED, the one End blinks.

Voice's lines are printed as `python -m rl_hardware.voice listen` prints them, without its duties column
(`rl_hardware.voice.lines`), before the arbiter's lines of their tick; a sonar line is printed at the start of a tick,
so it can come before a voice line heard earlier in that tick. A recording's caption shows each phrase from its time:
its comment, or the phrase in quotes. `--voice` works with every mode:

| Mode | With `--voice` |
| :--- | :--- |
| The viewer | The phrases play at their times, paced to the wall clock as the keys are; the keys work as before |
| `--headless` | Needs `--seconds`, as without voice |
| `--keys FILE`, `--demo` | Both play: the keys from the key script, the phrases from the voice script; with `--demo` they must fit its 19.5 s |
| `--record OUT.mp4` | As `--headless`, with the captions |
| `--explore`, `--map FILE --go-to NAME` | Voice outranks the task, as the keys do, and its task phrases replace the running task (Tasks by voice, below); `--headless` needs `--seconds` |
| `--check-model` | Refused, as every flag that runs something is |

Once the script has ended voice listens to silence until the run ends. A lease ends on its own, at most 3 s after its
move (`lease_end lease over`, and `voice drive ended: stopped sending` if it still held the drive). A stop still holding
stays voice's, which only voice's resume lifts, so a script that ends on a stop is noted before the run:

```text
note: the voice script ends on a stop at 5 s; only voice's resume lifts it, so the keys cannot.
```

The explorer or a go-to would then never move again, so with a task `--headless` needs `--seconds` (the maintainer's
decisions, 2026-12-23). **An error in the runner's wait ends the run:** voice listens inside it, where the physics and a
recording's frame writes run too, so a listener's error cannot be told from the world's (a full disk under `--record`,
a MuJoCo error). The robot is closed, its motors released, and the error comes out with its traceback (the
maintainer's decision, 2026-12-23); on the robot, where the listener has a thread of its own, the run goes on for the
other sources (above). Ctrl-C exits with 130, as without voice. The scripted recogniser takes no time and every wait
reads every frame due, so no lag, lost audio or failure halt happens here: `VOICE-1b` and the tests cover those.

`TESTING.md` `VR-12` runs these four scripts. `share.voice` and `share.keys`:

```text
0.5  robot lights on
1    robot forward
2.5  robot turn left
5    stop
5.5  robot forward
6    robot resume
6.5  robot back
7.5  robot forward @0.4
9    robot forward
11   robot lights off
```

```text
5.3  resume       # Home: refused, voice's stop holds
7    forward*2    # the keys take the drive from voice
8    back*2       # and let go: voice's lease is forfeited
```

With `--headless --seconds 12 --seed 3 --keys share.keys --voice share.voice` it prints, besides the sonar lines, and
exits with 0:

```text
   0.50 s  lights    on  ("robot lights on" conf 0.90)
   1.00 s  move      forward for 3 s  ("robot forward" conf 0.90)
   1.00 s  voice drive accepted: took the drive
   2.50 s  move      left for 2 s  ("robot turn left" conf 0.90)
   4.50 s  lease_end lease over
   4.50 s  voice drive ended: stopped sending
   5.00 s  halt      stop heard  ("stop" conf 0.90)
   5.00 s  voice stop accepted: halted
   5.30 s  keys resume refused: held by voice (user)
   5.50 s  ignore    halted: say "robot resume" first  ("robot forward" conf 0.90)
   6.00 s  resume    asked  ("robot resume" conf 0.90)
   6.00 s  voice resume accepted: resumed
   6.50 s  move      back for 3 s  ("robot back" conf 0.90)
   6.50 s  voice drive accepted: took the drive
   7.00 s  voice drive ended: taken by keys
   7.00 s  keys drive accepted: took the drive from voice
   7.00 s  voice drive refused: forfeited to keys: a new command takes it back
   7.50 s  ignore    not confident enough  ("robot forward" conf 0.40)
   8.00 s  keys drive ended: stopped sending
   9.00 s  move      forward for 3 s  ("robot forward" conf 0.90)
   9.00 s  voice drive accepted: took the drive
  11.00 s  lights    off  ("robot lights off" conf 0.90)
```

The 2.5 s turn replaces the forward lease and runs to 4.5 s. Between 8 and 9 s nobody drives: voice's back lease was
forfeited to the keys, and the keys let go. `explore.voice` and `explore.keys`:

```text
2    robot turn left
8    stop
9    robot resume
12   robot turn left
```

```text
8.5   resume
12.5  forward
13    back
```

With `--explore --headless --seed 1 --seconds 120 --keys explore.keys --voice explore.voice` voice takes the drive from
the explorer at 2.00 s and hands it back at 4.00 s; `8.00 s  voice stop accepted: halted` comes with `8.00 s  explore
drive ended: stopped by voice`, the keys' Home is refused at 8.50 s, and after `9.00 s  voice resume accepted: resumed`
the explorer takes the drive again at 9.10 s. The keys take voice's second turn over at 12.50 s and hand the drive back
to the explorer at 13.00 s, voice's forfeited lease ends at `14.00 s  lease_end lease over`, and the run ends
`48.90 s  explore task 1 of 1 (room) succeeded: complete (479 steps)` and `exploration complete at 48.9 s (479
steps)` (with a key script the closing line gives the exploration's own end, not the run's). SLAM maps the scans of
the halted second too (the explorer waits), so the run differs from one without the stop.

#### Tasks by voice (--explore, --map)

With `--explore` or `--map` a task list runs under the task executive, and `--voice` can give it tasks
(`rl_hardware.virtual.voice.voice_tasks`). The task phrases are commands only while a task list listens: with plain
`--voice`, and in `python -m rl_hardware.voice listen` on the robot, they are no command, and the grammar is the one of
Voice commands, above (`VoiceSettings(places=None)`). Tasks by voice are the virtual robot's only, and their places
come from the command line (the maintainer's decisions, 2026-12-24):

| Say | Does |
| :--- | :--- |
| `robot go to <place>` | Go to a named place: with `--explore` one given as `--place NAME=X,Y[,THETA]`, with `--map` one the saved map holds |
| `robot go home`, `robot go to start` | Go back to the start pose: the room's with `--explore`; with `--map` the one the go-to was told (moved by `--start-error`) |
| `robot explore`, `robot explore again` | Explore again on the map so far, with `--explore`; refused with `--map`, which has no SLAM session |

**A voice task replaces the running task.** The task running ends, reported `replaced: replaced by <name>`, and the
new one starts on the tick that acts on the phrase, the rest of the list following it; on a list that has ended it
starts at once. Voice prints `task      handed to the task list` for it: voice asks nothing of the arbiter, and the
executive takes the task from the same event. A stop still wins: a task heard while voice's stop holds, or in a stop's
tick, is handed over all the same but waits under the stop, as a stop pauses any task, until "robot resume". After a
failed leg the drive is halted, held as the task's stop; a task asked for then starts, but waits under that halt until
the keys' Home or "robot resume" lifts it. What cannot be done is refused, and the refusal printed with its reason
under the task's source:

- "robot explore" while an exploration is running or waiting: `explore refused exploring again: an exploration is
  running or waiting`, as for Insert (Reset and exploring again, above).
- "robot explore" with `--map`: `go_to refused exploring again: no SLAM session: explore needs --explore`.

A place no one gave ("robot go to garage") is no command at all (`ignore    no command`): the grammar holds only the
places given.

**The places voice can name** are, with `--explore`, the `--place` places given by position (`NAME=here` is known only
when the map is saved) and, with `--map`, the saved map's; `home` and `start` always name the start pose. A place is
said as its words in lower case: letters a to z and apostrophes, any other character a separator, so `--place
living-room=1,2` is said "robot go to living room". Voice cannot take a name with no word, with a digit or another
letter (`kitchen 2`, `café`: a recogniser hears only words), holding a stop word (`stop sign` would halt the robot),
holding `unk` (Vosk hears noise as `[unk]`), that is `home` or `start`, or that sounds the same as another name once
normalised. A command word or the wake word may name a place: with a place named `back`, "robot go to back" goes there
and "robot go back" is still a move. With `--explore --voice`, a `--place` voice cannot take is refused before the
robot starts, with exit status 2 (`--place stop sign: place 'stop sign' holds the stop word 'stop': saying it would
halt the robot; voice could not take it`); without `--voice` the names are not checked for voice. A saved map's names
cannot be changed, so with `--map` a place voice cannot take is left out of voice with a line before the run (`note:
voice cannot go to the map's place 'kitchen 2': ...`), and `--go-to` still goes there.

**The voice script holds the run open.** A headless or recorded `--explore` or `--map` run does not end before the
tick after the one that acts on the voice script's last phrase, as for a key script's last key, so a task asked for
after the list has ended still runs. The closing line is the last go-to that started, voice's or the command line's,
measured where the robot stood when that go-to ended (`went to desk: replaced by room at 30.0 s` for a leg "robot
explore" replaced), and the exit status is 0 when every go-to that was not replaced reached its place, else 5. A
replaced exploration closes `exploration replaced at 12.0 s (120 steps)`. With `a.voice`:

```text
10  robot explore
11  robot go to garage
12  robot go home
```

```bash
.venv/bin/python -m rl_hardware.virtual --explore --headless --seed 1 --seconds 120 --place desk=4.3,3.95 --go-to desk --voice a.voice
```

it prints, besides the sonar lines, and exits with 0 (Windows, 2026-12-31, on SLAM's 2.5 cm map):

```text
   0.00 s  explore drive accepted: took the drive
  10.00 s  explore refused exploring again: an exploration is running or waiting
  10.00 s  task      handed to the task list  ("robot explore" conf 0.90)
  11.00 s  ignore    no command  ("robot go to garage" conf 0.90)
  12.00 s  explore task 1 of 2 (room) replaced: replaced by start
  12.00 s  task      handed to the task list  ("robot go home" conf 0.90)
  16.80 s  explore task 2 of 3 (start) succeeded: reached (49 steps)
  20.20 s  explore task 3 of 3 (desk) succeeded: reached (34 steps)
exploration replaced at 12.0 s (120 steps)
went to desk: reached at 20.2 s (34 steps); 0.18 m from the place (true pose)
```

The exploration was still running at 10 s, so "robot explore" is refused; `garage` is no place; at 12 s "robot go
home" replaces the exploration, unfinished, with a leg to the start, and the leg to `desk` follows it on the map so far.
A report counts the list as it was when made, so the replaced exploration is `1 of 2` and the legs `of 3`. With the
same `--place` and no `--go-to`, a script holding `60 robot go to desk` lets the exploration complete (`54.30 s  explore
task 1 of 1 (room) succeeded: complete (544 steps)`), holds the run open to the phrase, and ends `69.50 s  explore task
2 of 2 (desk) succeeded: reached (96 steps)` and `went to desk: reached at 69.5 s (96 steps); 0.04 m from the place
(true pose)`. On a saved map (`dock.npz` from Saving a map and going to a named place, above), `--map dock.npz --go-to
dock --headless --seed 10008 --seconds 120 --voice c.voice` with `3 robot go home` and `4 robot explore` prints `3.00 s
go_to task 1 of 1 (dock) replaced: replaced by start`, `4.00 s  go_to refused exploring again: no SLAM session:
explore needs --explore`, `6.80 s  go_to task 2 of 2 (start) succeeded: reached (39 steps)` and `went to start:
reached at 6.8 s (39 steps); 0.07 m from the place (true pose)`, exit status 0. `TESTING.md` `VR-16` runs the three.

#### WAV clips

`rl_hardware.audio.wav` reads and writes WAV files as float samples: `read_wav(path)` returns the samples (full scale
[-1, 1), `float32`) and the rate, `write_wav(path, samples, rate)` writes one channel and returns how many samples
saturated. Only 16-bit PCM is read (convert another width with `sox in.wav -b 16 out.wav`), and several channels are
averaged to one. `play_wav(mic, path, at_ns=None)` reads a file, resamples it to the microphone's rate and plays it on
the microphone's timeline (any microphone with `format` and `play`, the `Playable` protocol: `VirtualMicrophone`).

`rl_hardware.audio.resample.resample(signal, from_rate, to_rate)` changes a whole clip's rate by the rational factor
of the two rates (48 kHz to 16 kHz is 1/3, 44.1 kHz to 16 kHz is 160/441) with a windowed-sinc filter: cutoff at 0.9
of the lower Nyquist frequency, 32 zero crossings each side, a Kaiser window of beta 8.6 (about 80 dB of stopband),
DC gain 1. A tone above the new Nyquist frequency is suppressed rather than folded into the speech band; a linear
interpolation would keep it at about -13 dB. The clip's first and last 2 ms or so are attenuated (beyond its ends is
taken as silence). The live path never resamples: a `plughw` device delivers 16 kHz itself.

```python
import numpy as np

from rl_hardware.audio.pcm import samples, tone
from rl_hardware.audio.virtual_microphone import VirtualMicrophone
from rl_hardware.audio.wav import play_wav, write_wav
from rl_hardware.fake_gpio import VirtualClock

write_wav("beep.wav", tone(1000.0, 0.5, 48_000), 48_000)  # a 48 kHz clip
clock = VirtualClock()
mic = VirtualMicrophone(clock)  # 16 kHz
played = play_wav(mic, "beep.wav", at_ns=100_000_000)  # resampled to 16 kHz, heard from 0.1 s
print(played.size, "samples at", mic.format.sample_rate, "Hz")
frames = [mic.read(320) for _ in range(40)]
loud = [f.timestamp_ns / 1e9 for f in frames if np.abs(samples(f)).max() > 1000]
print(f"heard from {loud[0]:.2f} s to {loud[-1] + 0.02:.2f} s")
```

```text
8000 samples at 16000 Hz
heard from 0.10 s to 0.60 s
```

Record clips on the robot with `arecord -D plughw:C,D -f S16_LE -r 16000 -c 1 -d 3 robot_forward__01.wav`
(`TESTING.md` `VOICE-2`): name each `<phrase with underscores>__<nn>.wav`, and `unknown__<nn>.wav` for speech that must
be no command. Keep them out of the repository.

#### A real microphone (arecord)

`rl_hardware.audio.arecord_microphone.ArecordMicrophone(device, *, clock)` is a `Microphone` that runs ALSA's
`arecord` (the `alsa-utils` package) as a child process and reads its raw 16-bit mono PCM from a pipe: Linux only, no
audio library and no extra. Use a `plughw:CARD,DEV` device: the plug layer converts the card's rate to 16 kHz, where a
`hw:` device that cannot record at 16 kHz would record at its own rate, which the microphone refuses at open
("rate is not accurate"). `list_capture_devices()` lists the cards' capture devices from `arecord -l`, each with its
`alsa_name`. `clock` is required: pass the drive's, `rl_hardware.linux_gpio.MonotonicClock()` on the robot, since the
listener refuses frames timed on another clock than its own.

```python
from rl_hardware.audio.arecord_microphone import ArecordMicrophone, list_capture_devices
from rl_hardware.audio.pcm import samples
from rl_hardware.linux_gpio import MonotonicClock

for device in list_capture_devices()[:2]:
    print(device.alsa_name, "-", device.card_name, "/", device.device_name)
clock = MonotonicClock()
with ArecordMicrophone("default", clock=clock) as mic:
    for _ in range(50):  # one second
        frame = mic.read(320)  # 20 ms at 16 kHz
    lag_ms = (clock.now_ns() - frame.end_ns) / 1e6
    print(
        f"last frame ends {lag_ms:.1f} ms ago, peak {abs(samples(frame)).max()}, dropped {frame.dropped}"
    )
```

On the Jetson Orin Nano with no microphone attached it lists the board's own audio engine (APE) and reads silence:

```text
plughw:1,0 - NVIDIA Jetson Orin Nano APE / fe.admaif@290f000.ADMAIF1 (*)
plughw:1,1 - NVIDIA Jetson Orin Nano APE / fe.admaif@290f000.ADMAIF2 (*)
last frame ends 0.1 ms ago, peak 0, dropped 0
```

- **The process.** arecord is run by its absolute path from an argument list, never a shell, with the device as one
  `--device=NAME` argument, stdin closed, and `LC_ALL=C`, so its messages are in its own words in any locale; an
  arecord found only through a relative PATH entry is refused. Only the device names of The real speaker (aplay),
  above, are taken (`default`, `hw`, `plughw` and a few more, with plain arguments), here and in the voice tool's
  `--device`: a name of your own from `.asoundrc` is refused. Closing, leaving a
  `with` block or dropping the microphone terminates arecord, waits 0.5 s, kills it if it is still running and reaps
  it (a process that outlives the kill by 2 s is left with a warning rather than hanging).
- **Failures halt.** A read that gets no audio for `timeout_ns` (1 s, wall time) and arecord exiting (device busy or
  unplugged; the exit code and its last messages are in the error) raise `MicrophoneError`, which halts the drive
  through `listen`.
- **Lost audio.** A reader that falls behind leaves the audio in ALSA's ring (`buffer_ns`, 500 ms); the pipe is shrunk
  to one page so it cannot hide more. Past the ring arecord prints `overrun!!! (at least X ms long)`, and the frame read
  when the line is seen counts that many samples in `dropped`, a failure of the listener, which halts the drive. arecord
  writes the audio from before the gap first, so the frames still waiting in the pipe keep their times and the timeline
  jumps only after them. X is a lower bound: on the Jetson's `default` device a 1.5 s stall reported 1202 ms and the
  frames after it looked about 160 ms older than they were, so the measured lag stays that much higher until the
  estimate catches up at 200 ppm, or the microphone is reopened (the voice tool's `listen` reopens it after lost audio).
  A device may grant a smaller ring than `buffer_ns`: the Jetson's `default` grants about 160 ms (a 350 ms stall lost
  213 ms and reported 52 ms), so there an overrun comes before the 250 ms lag guard. `TESTING.md` `VOICE-2` measures the
  robot's microphone.
- **Capture times.** A frame's `timestamp_ns` and `end_ns` are on `clock`: the stream's start, estimated from when the
  audio arrives, plus the sample index. The estimate is the earliest arrival seen, and it may move later only on a read
  that is caught up (the pipe had room for a period when the read began, so nothing waited behind it in ALSA's ring,
  and the read left less than one 20 ms period waiting, whatever the frame's size), by at most 200 ppm
  of the time since the last read (a sound card's crystal drifts by tens of ppm). No clock decides it: how long a read
  waited says nothing on a loaded machine. A reader that spends more than about 100 ms between 20 ms reads finds the
  pipe full and does not follow a slow card's drift.
  A reader that falls behind cannot drag it: its frames keep their capture times, the lag the listener measures
  grows with the real backlog and keeps showing while the backlog lasts, and the listener halts at 250 ms
  behind, before the 500 ms ring overruns. Audio lost with no message makes the frames after it look older by the loss
  (the safe direction). Consecutive frames may overlap or leave a gap of a few microseconds where the estimate is
  corrected. Audio that arrives more than 50 ms ahead of the timeline, with no overrun reported, counts as lost (the
  timeline is broken); a device whose first audio at open were more than 50 ms old would trip this once at start.

#### Speech recognition with Vosk

`rl_hardware.voice.vosk_recognizer` puts [Vosk](https://alphacephei.com/vosk/) (Kaldi, offline, on the CPU) behind the
recogniser seam. It needs the `voice` extra, Linux only (`./setup.sh` installs it there; CI does not):

```bash
.venv/bin/python -m pip install -e "./packages/rl-hardware[voice]" -c requirements-lock.txt
```

and a model, downloaded by hand: nothing in rl-hardware fetches one, and the code loads a model only from a path
(never by name or language, which make Vosk download one). The small English model, about 40 MB, checked against
the sha256 of the copy this repository was tested with on 2026-12-11 (Alpha Cephei publishes none):

```bash
mkdir -p ~/.cache/vosk && cd ~/.cache/vosk
curl -LO https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip
sha256sum vosk-model-small-en-us-0.15.zip  # 30f26242c4eb449f948e42cb302dd7a686cb29a3423a8367f99ff41780942498
unzip vosk-model-small-en-us-0.15.zip
export RL_VOSK_MODEL=~/.cache/vosk/vosk-model-small-en-us-0.15
```

`open_vosk(model_dir, settings)` loads the model and returns a `VoskRecognizer` limited to the grammar of the settings'
wake word and stop words (`intents.grammar_words`, each word on its own, plus `[unk]` for anything else); give the
listener and `VoiceSource` the same `VoiceSettings`, so the grammar and the parser agree. Every word is checked against
the model when it opens, since Vosk silently drops a word it does not know (a stop word it could never hear). A
directory that is no model, a missing `vosk` and an unknown word are refused by name, before the microphone opens.

- **What it reports.** A partial transcript (no confidence) when Vosk's hypothesis changes; Vosk repeats it every
  frame, so the same partial is reported once, until it changes, a final arrives or `reset()` is called. A final
  transcript when Vosk's endpoint decides the utterance ended, with the confidence of its least sure word (one doubtful
  word turns "robot back" into "robot left"; a mean would hide it) and `speech_end_ns`, when its last word ended on the
  microphone's clock. A final with no text (silence, a tone) reports nothing. `[unk]` stays in the text, so an
  utterance holding it is no command. `finish()` ends the utterance in progress, at the end of a clip.
- **How late.** Measured on the Jetson Orin Nano with this model and grammar on synthetic speech (a real voice is
  `TESTING.md` `VOICE-3` and `VOICE-4`): Vosk decodes in blocks of 240 ms; the final comes 0.7 to 1.0 s after the last
  word ends; a partial holding "stop" came with the block that held the word's end. So a spoken stop acts when that
  partial arrives and at worst with the final, up to about 1 s after the word: **not instantly**. The drive's watchdog
  and a physical stop are the safety path. (Vosk's partial words option, which delays every partial to about the
  final, is left off.)
- **Mistakes.** With a grammar this small, wrong words come out with full confidence too: synthetic "hello there" was
  heard as "halt go the" (the least sure word at 0.53), and steady white noise as "halt" (a false stop, the safe
  direction); the 0.6 confidence gate, the wake word and the exact phrase are the filters for moves. Speech that is no
  command (`[unk]`) may not reach its endpoint for 5 s. `VOICE-3` counts the false accepts and the false stops.
- **Cost.** About 1.1 ms of decoding per 20 ms frame (real-time factor 0.06) and about 180 MB of memory with the model
  loaded.

```python
import os

from rl_hardware.audio.virtual_microphone import VirtualMicrophone
from rl_hardware.audio.wav import play_wav
from rl_hardware.fake_gpio import VirtualClock
from rl_hardware.voice.settings import VoiceSettings
from rl_hardware.voice.vosk_recognizer import open_vosk

settings = VoiceSettings()
recognizer = open_vosk(os.environ["RL_VOSK_MODEL"], settings)
clock = VirtualClock()
mic = VirtualMicrophone(clock)
play_wav(mic, "robot_forward__01.wav")
for _ in range(200):  # 4 s of 20 ms frames
    for transcript in recognizer.accept(mic.read(320)):
        print(transcript.text, transcript.confidence, settings.intent_of(transcript))
```

With a synthetic "robot forward" as the clip, two partials, then the final:

```text
robot None None
robot forward None None
robot forward 1.0 Move(direction=<Direction.FORWARD: 'forward'>)
```

#### The voice tool

`python -m rl_hardware.voice` (`--model` defaults to `$RL_VOSK_MODEL`; `--wake-word`, `--stop-word` (repeated for
several) and `--min-confidence` set `VoiceSettings`):

- `devices` lists the capture devices by the `plughw:C,D` names to record from.
- `transcribe CLIP.wav ...` plays each clip into a virtual microphone (resampled to 16 kHz, then 1.5 s of silence so
  the endpoint can fire) and through the recogniser, and prints each transcript, what voice would act on it as
  and how long after the speech the final came. `--noise MOTORS.wav` mixes a recording into every clip. A clip named
  `<phrase with underscores>__<nn>.wav` is scored against its phrase's intent (`unknown__<nn>.wav` expects none), and
  the summary gives the share of commands recognised, the false accepts (a command acted on that was not said), the
  stops heard in scored clips where none was said, the stops heard in unscored clips (a motor recording alone, say),
  the delays and the decoding speed:

  ```text
  stop__flite_kal16.wav (expects stop)
      0.88 s  partial "stop"  -> stop
      1.84 s  final   "stop" conf 1.00  -> stop  0.88 s after the speech ended
    recognised
  unknown__flite_kal16.wav (expects nothing)
      0.88 s  partial "halt"  -> stop
      1.12 s  partial "go the"  -> nothing
      2.08 s  final   "go the" conf 1.00  -> nothing  0.85 s after the speech ended
    no command, as expected

  Commands recognised: 12 of 12 (100 %)
  False accepts: 0 (a command acted on that was not said)
  Stops heard where none was said: 1
  Not scored (no __ in the name): 2
  Stops heard in unscored clips: 0
  Speech end to final: median 0.76 s, max 0.88 s (12 clips)
  Decoding: 79.3 s of audio in 4.44 s (real-time factor 0.056); peak memory 184 MB
  ```

  (Synthetic speech from two speech synthesisers, three voices; a real voice is `VOICE-3`.)
- `listen --drive-config ROBOT.toml` runs voice live through the command arbiter, from `--device` (ALSA, `default` by
  default) or from WAV clips played in real time (`--wav CLIP.wav ...`, each followed by 1.5 s of silence; the run
  ends one tick after them), for `--seconds` or until Ctrl-C. The listener runs on a thread of its own
  (`start_listening`) and `VoiceSource`, at user priority in an `ArbiterStep`, is the step of `run_robot` at a 50 ms
  tick. It is a **dry run**: the drive is a real `DifferentialDrive` (ramp, watchdog, halt latch, its control thread)
  from the robot's drive settings (`[drive]` and `[motorplate]`; required, as the drive has no default limits), on a
  fake motor board, with a stand-in light. It prints each of voice's events, how long after the speech it came, the
  arbiter's decisions (`voice drive accepted: took the drive`), the board's duties, and at the end the ticks, the
  longest of them and the overruns; no motor is driven, and the dry run does not load the MOTORplate's or the SPI
  device's modules. `--drive` drives the real motors instead (below). A `watchdog_ms` under 100, two ticks, is
  refused, dry run or not. The model loads before the microphone starts. A move is taken on the next tick, up to
  50 ms after it is heard, and a lease ends on a tick. After lost audio the listener has halted the drive, and arecord
  is closed and opened again, since it under-reports an overrun and the frames after one look older than they are
  until the capture-time estimate catches up (`--wav` keeps its microphone: a new one would play the clips again). The
  run ends early when the listener ends, on an error from the microphone or the recogniser (after its halt), or when
  the drive's control thread fails. The fake board keeps every write, about 100 a second, so a dry run of hours holds
  a few hundred thousand of them in memory.

  ```text
  DRY RUN: no motor is driven; the drive runs on a fake motor board and its duties are printed.
  listening on robot_forward__flite_kal16.wav, stop__flite_kal16.wav, robot_lights_on__flite_slt.wav; Ctrl-C ends
     2.34 s  move      forward for 3 s  ("robot forward" conf 1.00)  0.90 s after the speech ended  | left +0.00 right +0.00, light off
     2.35 s  voice drive accepted: took the drive
     2.40 s  duties    left +0.15 right +0.15, light off
     2.65 s  duties    left +0.50 right +0.50, light off
     5.35 s  lease_end lease over  | left +0.50 right +0.50, light off
     5.35 s  voice drive ended: stopped sending
     5.40 s  duties    left +0.35 right +0.35, light off
     5.60 s  duties    left +0.00 right +0.00, light off
     5.70 s  halt      stop heard  ("stop")  | left +0.00 right +0.00, light off
     5.70 s  voice stop accepted: halted
     6.66 s  halt      stop heard again: already halted  ("stop" conf 1.00)  0.87 s after the speech ended  | left +0.00 right +0.00, light off
    11.70 s  lights    on  ("robot lights on" conf 1.00)  0.90 s after the speech ended  | left +0.00 right +0.00, light on
  240 ticks of 50 ms: the longest 0.0 ms, 0 overran
  ```

  (The tests' fakes, `--seconds 12`, with a recogniser scripted at the times of a Vosk run on these clips; on the Jetson
  the longest tick is the measure `VOICE-4` records.) The halt came from the partial "stop", 0.09 s before the end of
  the word that the final reported; the final itself came 0.96 s after it, a stop heard again while voice's stop holds
  (`already halted`). The first of a run of the listener's failures while voice's stop holds (a stall, lost audio)
  prints likewise, as `<why>: already halted`. The move is taken on the tick after it is heard. Exit status 0, 1 when a
  device, the model, a clip or the motor board fails or the listener does not end (stuck in its recogniser), 2 on a
  usage error, 130 after Ctrl-C, and 128 plus the signal's number after another one (SIGTERM, SIGHUP, Ctrl-\, Ctrl-Z,
  and Ctrl-Break on Windows, 149). A closed terminal can give another status, as nothing can be printed to it any more.
- `listen --drive-config ROBOT.toml --drive` runs the same loop on the **real motors**: the MOTORplate on this
  Jetson's header, at the address and on the channels of the drive settings (it needs the `gpio` extra and SPI0, as
  `motorplate_cli` does). **First run `VOICE-5` of `TESTING.md` with the wheels off the ground.** Nothing senses an
  obstacle, so keep a hand on the motor supply's switch, and never leave it running unattended.

  - It starts halted, under voice's own stop (`voice stop accepted: halted` on the first tick, `not started`).
    Nothing moves until "robot resume" is heard, and each move is one command: "robot forward" drives for 3 s at
    0.2 m/s (about 0.6 m), a turn for 2 s.
  - "stop" halts at any confidence, but not at once: up to about 1 s after the word (about 0.2 m). A "stop" the
    motors' noise hides does nothing; then the robot stops when the 3 s are over.
  - It refuses what would weaken a stop: `--wav`, a `--min-confidence` under 0.6, `--stop-word`s without `stop`, a
    `watchdog_ms` outside 100 to 300 (250 is a good value) and a `period_ms` over 50.
  - Every way out stops the motors first: Ctrl-C, Ctrl-Z, a closed terminal, `kill`, a failed microphone, recogniser
    or motor write. Lost audio halts it, and it listens on with a new arecord; "robot resume" lifts that halt only
    once voice has heard 1 s whole and in time (one heard while it is failing is ignored, `heard while the listener
    is failing`), and each move then needs a new command.
  - A recogniser that hangs stops the wheels within about 0.3 s: the listener's watch halts the drive when no frame
    is done for 250 ms (`not listening: no frame in N ms`).
  - After `kill -9`, the kernel running out of memory, a crash in native code (Vosk's is in this process) or a freeze
    of 0.5 s, the motor guardian (above) stops the motors, and says so. Without a guardian it refuses to drive. If
    `listen` will not end, cut the motor supply, or run the `kill -9` it prints when it starts. If a wheel still turns
    after that, run the `stop` it prints.

  ```text
  LIVE: the motors are driven. Halted: say "robot resume" to start. Nothing senses obstacles: keep the motor supply's switch in reach.
  A second process stops the motors if this one dies or freezes. If this one will not end, cut the supply, or: kill -9 <pid>
  If a wheel still turns: .../.venv/bin/python -m rl_hardware.motorplate_cli stop --address 0
  listening on plughw:2,0; Ctrl-C ends
     0.00 s  halt      not started  | left +0.00 right +0.00, light off
     0.00 s  voice stop accepted: halted
     2.56 s  ignore    halted: say "robot resume" first  ("robot forward" conf 1.00)  | left +0.00 right +0.00, light off
     3.04 s  resume    asked  ("robot resume" conf 0.90)  | left +0.00 right +0.00, light off
     3.05 s  voice resume accepted: resumed
     7.60 s  move      forward for 3 s  ("robot forward" conf 1.00)  | left +0.00 right +0.00, light off
     7.60 s  voice drive accepted: took the drive
     7.65 s  duties    left +0.50 right -0.50, light off
    10.60 s  lease_end lease over  | left +0.50 right -0.50, light off
    10.60 s  voice drive ended: stopped sending
    10.65 s  duties    left +0.00 right +0.00, light off
  220 ticks of 50 ms: the longest 0.0 ms, 0 overran
  ```

  (A rehearsal through the tests' fakes, `--seconds 11`, on a simulated plate with a scripted recogniser and a
  right motor wired the other way round, `right_inverted = true`, so its duty is negative while it drives forward;
  the real plate is `VOICE-5`.)

## Training

### Quick Start: Train Your First Agent

The fastest way to try the framework is to run the training script with the default
random-agent baseline configuration:

```bash
python train.py --config configs/cartpole_default.yaml
```

By default, `configs/cartpole_default.yaml` trains for `total_steps: 50000` environment steps.

For a quick smoke-test pass `--num-episodes 50` (or `--total-steps 2000`), or create a minimal config:

```yaml
# configs/quick_test.yaml
environment:
  name: "CartPole-v1"
  max_episode_steps: 500
  seed: 42            # reproducible sequence of start states (each episode differs)

agent:
  type: "random"
  config:
    seed: 42          # makes action selection reproducible

training:
  num_episodes: 50
  max_steps_per_episode: 500
  eval_frequency: 10
  save_frequency: 50
  checkpoint_dir: "./checkpoints"
  log_dir: "./logs"
```

Then run:

```bash
python train.py --config configs/quick_test.yaml
```

To generate and save learning-curve plots during training, include `--plot` on your initial run (it needs the
`plot` extra, which the setup scripts and `requirements-dev.txt` install):

```bash
python train.py --config configs/quick_test.yaml --plot
```

> Note: Running `train.py` again with `--plot` will start a new training run and then save plots,
> it does **not** only load and plot previous results.

### Train specific agent configurations

```bash
# Random baseline
python train.py --config configs/cartpole_default.yaml

# REINFORCE
python train.py --config configs/cartpole_reinforce.yaml

# Actor-Critic
python train.py --config configs/cartpole_actor_critic.yaml

# PPO
python train.py --config configs/cartpole_ppo.yaml

# DQN
python train.py --config configs/cartpole_dqn.yaml

# Pendulum Continuous Actor-Critic
python train.py --config configs/pendulum_actor_critic.yaml

# Pendulum Continuous PPO
python train.py --config configs/pendulum_ppo.yaml

# Pendulum DDPG
python train.py --config configs/pendulum_ddpg.yaml

# Pendulum TD3
python train.py --config configs/pendulum_td3.yaml

# Pendulum SAC (64x64 networks, updating after every step; about 9 minutes)
python train.py --config configs/pendulum_sac.yaml

# Acrobot DQN and PPO
python train.py --config configs/acrobot_dqn.yaml
python train.py --config configs/acrobot_ppo.yaml

# MountainCar DQN (learns, does not reliably solve)
python train.py --config configs/mountaincar_dqn.yaml

# Taxi DQN and PPO with the environment's action mask (both solve 5 of 5), and their twins without it
# (solve none)
python train.py --config configs/taxi_dqn.yaml
python train.py --config configs/taxi_ppo.yaml
python train.py --config configs/taxi_dqn_unmasked.yaml   # writes under checkpoints/unmasked and logs/unmasked

# MountainCarContinuous DDPG with Ornstein-Uhlenbeck exploration noise
python train.py --config configs/mountaincar_continuous_ddpg.yaml

# MountainCarContinuous TD3 at 400x300 on the PyTorch backend (needs ./setup.sh --profile gpu)
.venv-gpu/bin/python train.py --config configs/mountaincar_continuous_td3.yaml

# LunarLander random baselines, discrete and continuous (need Box2D: see LunarLander (Box2D) under Installation)
python train.py --config configs/lunarlander_default.yaml
python train.py --config configs/lunarlander_continuous_default.yaml

# LunarLander DQN (rl-zoo settings; solves 200)
python train.py --config configs/lunarlander_dqn.yaml

# LunarLanderContinuous TD3 at 400x300 on the PyTorch backend (needs ./setup.sh --profile gpu; solves 200)
.venv-gpu/bin/python train.py --config configs/lunarlander_continuous_td3.yaml

# LunarLanderContinuous SAC at 400x300 on the PyTorch backend (needs ./setup.sh --profile gpu; solves 200)
.venv-gpu/bin/python train.py --config configs/lunarlander_continuous_sac.yaml

# BipedalWalker random baseline (needs Box2D: see LunarLander (Box2D) under Installation)
python train.py --config configs/bipedalwalker_default.yaml

# BipedalWalker SAC and TD3 at 400x300 on the PyTorch backend, 500,000 steps each (needs ./setup.sh --profile gpu;
# about 0.9 and 1.3 hours alone on the Jetson's GPU, estimated; SAC reaches 300 on 4 of 5 seeds, TD3 on 2 of 5)
.venv-gpu/bin/python train.py --config configs/bipedalwalker_sac.yaml
.venv-gpu/bin/python train.py --config configs/bipedalwalker_td3.yaml

# InvertedPendulum random baseline, and SAC and TD3 at 64x64 in NumPy, 150,000 steps each (needs MuJoCo: see MuJoCo
# tasks under Installation; about 28 and 19 minutes a seed with three runs at once; SAC reaches 950 on 5 of 5 seeds,
# TD3 on 4 of 5)
python train.py --config configs/invertedpendulum_default.yaml
python train.py --config configs/invertedpendulum_sac.yaml
python train.py --config configs/invertedpendulum_td3.yaml

# InvertedDoublePendulum random baseline, and SAC and TD3 at 64x64 in NumPy, 300,000 steps each (needs MuJoCo; about
# 58 and 40 minutes a seed with three runs at once; both reach 9100 on 5 of 5 seeds, SAC holds it on 5, TD3 on 4)
python train.py --config configs/inverteddoublependulum_default.yaml
python train.py --config configs/inverteddoublependulum_sac.yaml
python train.py --config configs/inverteddoublependulum_td3.yaml

# Hopper random baseline (needs MuJoCo)
python train.py --config configs/hopper_default.yaml

# Hopper SAC (256x256) and TD3 (400x300) on the PyTorch backend, 1,000,000 steps each (needs ./setup.sh --profile gpu;
# about 3 hours a seed; no seed of 5 reached 3800). Each checkpoint holds the replay buffer, up to about
# 209 MB, so they save every 500 episodes
.venv-gpu/bin/python train.py --config configs/hopper_sac.yaml
.venv-gpu/bin/python train.py --config configs/hopper_td3.yaml

# HalfCheetah random baseline, 100,000 steps: 100 episodes of 1,000 (needs MuJoCo)
python train.py --config configs/halfcheetah_default.yaml

# HalfCheetah SAC (256x256) and TD3 (400x300) on the PyTorch backend, Hopper's settings, 1,000,000 steps (1,000
# episodes) each (needs ./setup.sh --profile gpu; about 3 hours a seed; 5 of 5 seeds reach 4800). Each
# checkpoint holds the replay buffer, up to about 330 MB, so they save every 500 episodes: two checkpoints a run
.venv-gpu/bin/python train.py --config configs/halfcheetah_sac.yaml
.venv-gpu/bin/python train.py --config configs/halfcheetah_td3.yaml

# Reacher random baseline, 5,000 steps: 100 episodes of 50 (needs MuJoCo)
python train.py --config configs/reacher_default.yaml

# Reacher SAC and TD3 at 64x64 in NumPy, 150,000 steps (3,000 episodes) each (needs MuJoCo; about 28 and 20 minutes
# a seed with two or three runs at once; no seed of 5 reached -5 in training, all 10 did in greedy evaluation)
python train.py --config configs/reacher_sac.yaml
python train.py --config configs/reacher_td3.yaml

# Navigation random baselines, discrete and continuous (threshold 7.0, far above random; see docs/learn/challenges/navigation.md)
python train.py --config configs/navigation_default.yaml
python train.py --config configs/navigation_continuous_default.yaml

# Navigation PPO and DQN (Navigation-v0), PPO and TD3 (NavigationContinuous-v0); about 5 minutes for PPO, 15 for DQN
# and TD3 a seed with three runs sharing the CPU (DQN's result: see docs/learn/challenges/navigation.md)
python train.py --config configs/navigation_ppo.yaml
python train.py --config configs/navigation_dqn.yaml
python train.py --config configs/navigation_continuous_ppo.yaml
python train.py --config configs/navigation_continuous_td3.yaml
```

### Run any agent from one base config (quick overrides)

You can override both the agent type and number of episodes directly from CLI without
editing YAML files:

```bash
# quick random agent run
python train.py --config configs/cartpole_default.yaml --agent-type random --num-episodes 50

# quick REINFORCE run
python train.py --config configs/cartpole_default.yaml --agent-type reinforce --num-episodes 200

# quick Actor-Critic run
python train.py --config configs/cartpole_default.yaml --agent-type actor_critic --num-episodes 200

# quick PPO run
python train.py --config configs/cartpole_default.yaml --agent-type ppo --num-episodes 200

# quick DQN run
python train.py --config configs/cartpole_default.yaml --agent-type dqn --num-episodes 200
```

The challenge comes from the config's `environment.name`, which must be a registered challenge's environment id
exactly (`Acrobot-v1`, `BipedalWalker-v3`, `CartPole-v1`, `HalfCheetah-v5`, `Hopper-v5`,
`InvertedDoublePendulum-v5`, `InvertedPendulum-v5`, `LunarLander-v3`, `LunarLanderContinuous-v3`, `MountainCar-v0`,
`MountainCarContinuous-v0`, `Navigation-v0`, `NavigationContinuous-v0`, `Pendulum-v1`, `Reacher-v5` or `Taxi-v4`); any
other name is an error that lists the options. `--challenge acrobot`, `bipedalwalker`, `cartpole`, `halfcheetah`,
`hopper`, `inverteddoublependulum`, `invertedpendulum`, `lunarlander`, `lunarlander_continuous`, `mountaincar`,
`mountaincar_continuous`, `navigation`, `navigation_continuous`, `pendulum`, `reacher` or `taxi` must agree with that
name, and is required for a config that has no `environment.name`.
An agent the challenge does not support (for example `--agent-type dqn` on Pendulum) is rejected before training.

### Visualization and video recording

Outputs are partitioned into per-challenge and per-agent folders so runs never overwrite one another:
`checkpoints/<challenge>/<agent_type>/`, `videos/<challenge>/<agent_type>/`, `plots/<challenge>/<agent_type>/`,
and `logs/<challenge>/<agent_type>/` (for example `checkpoints/cartpole/ppo/agent_episode_1400.pt` or
`checkpoints/pendulum/ppo/agent_episode_200.pt`). Re-training the same agent replaces that agent's previous
outputs; copy its folders first to keep a run. Logs in `logs/` are timestamped per run.

### Resuming a run

`train.py` saves a checkpoint every `save_frequency` episodes and once more after its last episode, so the newest
checkpoint holds the final weights (an interrupted run keeps only the periodic ones; the
benchmark writes none). Every
checkpoint is two files: `agent_episode_<n>.pt` (the agent, its optimizer state, generators and any replay buffer) and
`trainer_episode_<n>.npz` beside it (the episode and step counts, reward history, evaluation seed and the training
environment's generators, the curriculum if any, and a hash of the agent file, so a mismatched pair is refused).
Resuming from one continues the run so that it ends exactly as it would have without the stop; the budget counts what
was already trained, and checkpoint numbering continues (a run ending on a multiple of `save_frequency` writes no
extra file, and resuming with the budget already met writes none):

```bash
python train.py --config configs/cartpole_ppo.yaml --resume checkpoints/cartpole/ppo/agent_episode_300.pt
```

Use the same config (and `--agent-type` or budget flags) as the original run; hyperparameter changes are not
detected, except network sizes: a checkpoint saved with another `hidden_dim` or `hidden_sizes` is refused, naming the
entry and both shapes, before anything is loaded (as by `record.py`, `export.py` and `robustness.py`). With
`--record-video` the resumed run records the same clips, under the same episode numbers, as an
uninterrupted run would; into the original video folder Gymnasium warns "Overwriting existing videos", but the
earlier clips are kept, as the new ones have later numbers. A resumed run writes new timestamped log files, and
checkpoints saved before 2026-10-21 hold no trainer state and cannot be resumed.

For a full run with saved learning-curve plots (saved to `plots/ppo/`):

```bash
python train.py --config configs/cartpole_ppo.yaml --plot
```

To visualize live training locally (requires display):

```bash
python train.py --config configs/cartpole_ppo.yaml --render
```

For headless visualization (saved MP4 videos):

```bash
python train.py --config configs/cartpole_ppo.yaml --record-video
```

### Basic/default run

Run training with defaults (`configs/cartpole_default.yaml`):

```bash
python train.py
```

## Recording

### Record Training Videos (Headless / SSH)

If you are running on a headless machine such as an **NVIDIA Orin Nano accessed via SSH**,
there is no display available so `--render` will not work. Use `--record-video` instead to
save MP4 videos of training episodes to disk. No display or X server is required.

First, install the optional video dependencies:

```bash
pip install -e "./packages/rl-core[video]"
# or: pip install imageio-ffmpeg "gymnasium[classic-control]"
```

Then run training with video recording:

```bash
python train.py --record-video
```

Videos are saved to `./videos/<agent_type>/` by default. Use `--video-dir` to choose a different
location (used exactly as given):

```bash
python train.py --record-video --video-dir /path/to/videos
```

By default a clip is recorded every `eval_frequency` training episodes (configured in the YAML
file, default 100). Clips are named after the training episode they show
(`cartpole-training-episode-<N>.mp4`); evaluation episodes are never recorded. Use
`--video-every` to change the interval:

```bash
# Record every 25th training episode as its own clip
python train.py --record-video --video-every 25
```

Every recorded episode is rendered and encoded frame by frame, so small intervals slow training
down (recording all 1000 random-agent episodes takes ~6 minutes instead of ~8 seconds).

The localization video (`python -m rl_navigation.localization_video`, see
[Estimation](learn/navigation/estimation.md#watching-one-trial)) does not record an
agent: it takes a required `--output` path and never writes into `videos/` on its own. Recordings kept by hand go in
`videos/navigation/localization/`, git-ignored like the rest of `videos/`.

### Record a Trained Agent

To get one longer video of a trained agent, record it from a checkpoint after training. This
does not slow training down:

```bash
python record.py --config configs/cartpole_ppo.yaml --checkpoint checkpoints/cartpole/ppo/agent_episode_1400.pt --episodes 5
```

`record.py` loads the agent type from the config (or `--agent-type`), plays `--episodes`
evaluation episodes (default 5) and saves them as one
`videos/<challenge>/<agent_type>/<challenge>-playback-full.mp4` (`--video-dir` to change).
A checkpoint trained on the PyTorch backend records without PyTorch, through the NumPy agent.
A well-trained agent balances for the full 500 steps, i.e. 10 seconds per episode.

After training, copy the videos to your local machine and open them in any video player:

```bash
# From your local machine
scp -r user@orin-nano:/path/to/AI/videos .
```

## Export

### Export a Trained Agent to C

To run a trained policy without Python, on a microcontroller or a robot, export it as one self-contained C99
header:

```bash
python export.py --config configs/cartpole_ppo.yaml --checkpoint checkpoints/cartpole/ppo/agent_episode_600.pt --output policy_weights.h
```

The header holds the weights as `float` arrays (hexadecimal literals, exact in float32) and two functions,
`policy_outputs(obs, out)` and `policy_act`: `int policy_act(const float *obs)` for a discrete agent, `void
policy_act(const float *obs, float *action)` for a continuous one. It acts as `select_action(obs, training=False)` does,
including the agent's observation normalisation, and needs only `<math.h>` (link with `-lm`). A header that normalises
refuses to compile with `-ffast-math` or `-Ofast`, which may undo the two-step subtraction that keeps the normalisation
exact enough; leave out another compiler's equivalent too (MSVC's `/fp:fast`). Its input is the observation after the
environment's `mask_velocity`, `frame_stack` and `frame_deltas`, which the header's comment names but does not apply.

Every agent with a network exports: REINFORCE, Actor-Critic and PPO (discrete and continuous), DQN (plain and dueling),
DDPG, TD3 and SAC (its mean). A checkpoint trained on the PyTorch backend exports without PyTorch, through the NumPy
agent. The random agents are refused ("has no network to export") before the checkpoint is read. Before writing the
header, `export.py` plays `--verify-episodes` greedy episodes (default 3; 0 skips this), compiles the header with `$CC`,
`cc`, `gcc` or `clang`, and checks its outputs against NumPy's on every observation, to within 1e-5 absolute plus 1e-5
relative; the summary gives the worst error as a share of that tolerance. If they disagree it writes no header and exits
with status 1; without a compiler it writes the header unchecked and exits with status 1. A discrete action may differ
only where NumPy's two best outputs are that close; these are reported as near-ties.

### Export a Trained Agent to ONNX

For a device with an ONNX runtime (onnxruntime, TensorRT, OpenVINO and others), export the same policy as an ONNX
model. It needs the `onnx` extra (`pip install -e "./packages/rl-core[onnx]"`; the setup scripts install it):

```bash
python export.py --format onnx --config configs/cartpole_ppo.yaml --checkpoint checkpoints/cartpole/ppo/agent_episode_600.pt --output policy.onnx
```

The model takes `observation` (float32, `[batch, observation size]`; one observation is a batch of one) and gives
`outputs` (the network's outputs) and `action`: an int64 index per row for a discrete agent, a float32 action vector
for a continuous one. Like the header it includes the observation normalisation and the action head, and takes the
observation after `mask_velocity`, `frame_stack` and `frame_deltas`. The weights are float32; the model uses opset 17
and IR version 8, which onnxruntime has loaded since 1.14; its metadata names the agent, the checkpoint (with its
SHA-256), the action head and the observation settings.

The same agents export, and the check is the same, run in onnxruntime instead of a compiler. The model is written only
when it passes. A normalising model subtracts the mean in two steps, which onnxruntime on the CPU keeps; a runtime whose
optimiser merges them may lose that precision unseen, so compare the outputs on the device. Without `onnx`, or without
`onnxruntime` when checking, `export.py` stops before loading anything, names the install command and exits with status
1 (`--verify-episodes 0` writes it unchecked, needing only `onnx`).

### Export a Trained Agent to JSON

For a program that runs the policy with a small reader of its own (a game in C#, for example), export a discrete
policy's weights as one JSON file. It needs no compiler and no extra package:

```bash
python export.py --format json --config configs/cartpole_ppo.yaml --checkpoint checkpoints/cartpole/ppo/agent_episode_600.pt --output policy.json
```

The file holds the layers' weights, the observation normalisation, the checkpoint's name and SHA-256, and up to 72 test
cases: observations from the greedy episodes with the outputs and action a reader must get, for the reader's own tests.
[json-weights.md](json-weights.md) specifies the format, how to run it and what a reader should refuse. Like the other
formats it names `mask_velocity`, `frame_stack` and `frame_deltas` without applying them.

REINFORCE, Actor-Critic, PPO and DQN (plain and dueling) export; an agent with continuous actions is refused. The
check is the same, with the file read back and run from its own numbers, and a file that fails is not written.
`--verify-episodes 0` writes it unchecked and without test cases.

## Experiments

### Multi-Agent Benchmarking

Run an automated comparative benchmark across all algorithms over reproducible seeds:

```bash
# Benchmark all agents on CartPole, each for its own config's budget, across seeds 42 and 123
python benchmark.py --challenge cartpole \
    --agents random reinforce actor_critic ppo dqn --seeds 42 123

# Quick comparison between PPO and DQN, both for 150 episodes
python benchmark.py --challenge cartpole --agents ppo dqn --episodes 150 --seeds 42
```

The benchmark saves a learning-curve plot unless given `--no-plot`; without the `plot` extra it stops before any
run and says to install it or pass `--no-plot`.

Without `--episodes` or `--steps`, each agent trains for its own config's budget (`configs/<challenge>_<agent>.yaml`,
or `<challenge>_default.yaml` for the random agent): `training.total_steps` environment steps when set, else
`training.num_episodes` episodes. A step budget finishes the episode that crosses it. A run counts as solved when its
average training reward over `--window` consecutive episodes (default 100) reaches the challenge's threshold (475 for
CartPole-v1, -200 for Pendulum-v1); the report gives the episode and the environment steps it took, and **Held**: the
share of runs whose last `--window` episodes still average at or above the threshold. The final greedy evaluation is
reported in its own column and does not count as a solve. `train.py --total-steps N` trains for a step budget too.
Without `--agents`, every agent the challenge supports runs. Before any agent trains, the benchmark checks that each
one's config can be built, so a backend that is not installed stops the run at once: the MountainCarContinuous TD3
config needs PyTorch, so outside `.venv-gpu` name the others (`--challenge mountaincar_continuous --agents random
ddpg`).

Outputs:

- Markdown summary table: [`docs/benchmarks/cartpole_results.md`](benchmarks/cartpole_results.md), the tracked
  report (without `--report`; under the repository root from any folder)
- Comparative learning curve plot: for the tracked report `docs/images/benchmarks/cartpole_learning_curves.png`,
  which the report links and the benchmark lists in `scripts/doc_media.json` with the command that made it, so a
  full rerun commits all three; for any other `--report`, `benchmark_comparison.png` in the output folder, and
  nothing under `docs/` is written. A tracked rerun with `--no-plot` keeps linking the committed PNG and says it
  is from an earlier run
- Raw metrics JSON: `plots/benchmarks/cartpole/benchmark_metrics.json` (or `--output-dir`)

Every curve PNG is drawn at 100 dpi in 64 colours. A tracked one is checked against the PNG budget in
`scripts/doc_media.json` (`png_kib`, 60 KiB;
[CONTRIBUTING.md §5](../CONTRIBUTING.md#5-generated-artifacts-logs--checkpoints)): if it is over, the
benchmark redraws it with 32 colours, then at 80 and 60 dpi, and if it is still over it stops with an error naming
the file and the budget before it writes the report or the manifest (the metrics JSON is already saved). A smoke
or scratch run passes `--report` and `--output-dir` into scratch.

### Configuration

Configuration files are in YAML format. Here's an example:

```yaml
# Environment settings
environment:
  name: "CartPole-v1"
  render_mode: null
  max_episode_steps: 500
  seed: 42
  # frame_stack: 4        # optional, every challenge: the last 4 observations, oldest first, as one vector
  # mask_velocity: true   # optional, every challenge but Navigation: zero the velocity entries (partially observed)
  # frame_deltas: true    # optional, with frame_stack >= 2: the newest frame, then the differences between frames
  # obs_noise_std: 0.05   # optional: noise and domain randomization, the settings evaluation always plays
  # curriculum:           # optional: train from easier settings up to the ones above (see Curriculum below)
  #   mode: step          #   linear | step | reward_threshold
  #   episodes: 400       #   linear and step: training episodes to reach the target
  #   stages: 4           #   step and reward_threshold
  #   start: {obs_noise_std: 0.0}

# Agent settings
agent:
  type: "random"  # Options: "random", "reinforce", "actor_critic", "ppo", "dqn"
  config:
    seed: 42
    # normalize_observations: true  # optional: running mean and variance of the inputs, saved with the
    #                               #   checkpoint (every agent; DQN, DDPG, TD3 and SAC store raw observations
    #                               #   and normalise each sampled batch)

# Training settings
training:
  num_episodes: 1000
  # total_steps: 100000  # optional: train for this many environment steps instead (num_episodes is then ignored)
  # update_every: 1      # optional: update every N steps inside the episode, not after it (DQN, DDPG, TD3, SAC;
  #                      #   the continuous Actor-Critic with n_steps equal to it, as A2C)
  # num_envs: 1          # optional: training environments stepped in lockstep (REINFORCE, both Actor-Critics, PPO with
  #                      #   update_every, and the random agents; see "Several training environments")
  # env_pool: inline     # optional, with num_envs: "inline" steps them one after another, "threaded" at the same time,
  #                      #   for environments whose step waits (on another process); the results are the same
  max_steps_per_episode: 500
  eval_frequency: 100
  save_frequency: 100
  checkpoint_dir: "./checkpoints"
  log_dir: "./logs"
```

### Several training environments

`training.num_envs: N` (default 1) trains from N copies of the `environment` section's environment, stepped in
lockstep in one process. Without the key, or with 1, training is exactly what it was (`tests/test_trainer_golden.py`
holds it to a recording). With N above 1:

- Environment 0 keeps the section's seed; environment i gets `rl_core.seeding.env_seed(seed, i)`, its own stream
  of the run's seed (not `seed + i`, under which seed 1's second environment would replay seed 2's first).
- Each vector step chooses every playing environment's action in environment order, then steps them all. An
  episode that ends (terminated, truncated, or cut at `max_steps_per_episode`) goes to the agent as one batch,
  exactly as a single environment's would, and is then recorded. The records, the solve rule and the 100-episode
  window count finished episodes in the order they finish. A time-limit cut still bootstraps and a termination
  does not, for the agents that bootstrap.
- Evaluation and a checkpoint run once, at the end of the vector step in which their frequency was crossed, and the
  checkpoint is named by the episodes recorded then (`agent_episode_<n>` need not be a multiple of `save_frequency`).
- Once the budget is met no new episode starts; episodes in flight finish and are trained on, so `total_steps` can
  be overshot by up to `(N - 1) × max_steps_per_episode` more than with one environment.
- The observation normaliser sees every environment's observations; the curriculum gives each environment its
  settings before each of its resets. An episode that began under an earlier curriculum stage is recorded with the
  difficulty at its end.
- `training.env_pool` says how a vector step runs: `inline` (the default) steps the environments one after another,
  `threaded` at the same time, each in a thread of its own. The numbers are the same bit for bit, checkpoints
  included (one exception: `np.errstate`, below), and a run may be resumed with the other one. With one environment
  the key changes nothing.
  - Use `threaded` only where `step` waits or releases the GIL, such as a simulator run as a child process. An
    environment computed in Python, as Pendulum is, trains slower with it. Measured 2026-12-14 on the Jetson with the
    8 environments of `configs/pendulum_actor_critic.yaml` (`OPENBLAS_NUM_THREADS=1`, training time without evaluation
    or checkpoints, 3 runs each): about 5,300 steps/s inline against 2,200 threaded; with a 5 ms sleep
    added to every step to stand in for a wait, 184 against 893.
  - The environments must not share state they change, and one that starts a process in `reset` should use
    `subprocess` or multiprocessing's `spawn`: a plain `fork` while other threads run may deadlock the child.
  - An environment is built and closed in the main thread, but reset and stepped in a thread of its own, always the
    same one, which ends before `env.close()`. What is bound to a thread and made in `reset` therefore works in `step`
    but not in `close()`, and what is bound to the thread of the constructor works in neither `reset` nor `step`: an
    SQLite connection or an OpenGL context, for example. A child process started in `reset` with Linux's
    `PR_SET_PDEATHSIG` is killed when training ends, before `env.close()`.
  - NumPy's `errstate` is per thread as well: a `with np.errstate(...)` around training does not reach the steps, so
    set it inside the environment.
  - When an environment raises, the others finish their step first, then the error ends the run (the lowest
    environment's, if several failed). The error is logged at once when others are still being waited for, and so is
    one that is not raised. Give a step that can hang a timeout of its own: nothing here ends it.
  - Ctrl-C waits for the steps in progress too, and the threads then end with training. A second Ctrl-C stops waiting
    for a step that hangs. If closing its environment does not make that step return, its thread stays, and the
    process may need another Ctrl-C to exit.
- `--resume` restores every environment's generators and refuses a different `num_envs`. The episodes in flight at
  the checkpoint are lost, so a resumed run is reproducible but is not the uninterrupted run.
- Without `update_every`, REINFORCE, both Actor-Critics and the random agents accept it. Each update is one
  finished episode, so the other environments' episodes in flight were partly played by an earlier policy (up to
  N - 1 updates old).
- With `update_every: k`, one clock runs across the environments: every k vector steps the agent gets every
  environment's steps of that window in one call (`update_segments`), each a run of one environment's steps that
  ends where its episode or the window ended (a window cut bootstraps from its next state). An environment whose
  episode ended inside the window gives two: the end of the old episode and the start of the new. What is left
  when training ends goes in a last call. With one environment `update_every` keeps restarting its chunks with each
  episode, as before. An episode that ends off a window boundary is recorded, and any evaluation or checkpoint
  of that vector step runs, before its last steps (up to `update_every - 1`) are trained on at the window's end,
  so such a checkpoint's agent has not seen them; with one environment the update comes first.
  - The continuous Actor-Critic (`n_steps` equal to `update_every`) makes one Adam step over the window's N × k
    transitions: every segment's GAE targets from the same weights, each bootstrapped by its own end, advantages
    normalised over the window when `normalize_advantages` is on, the loss averaged over all of them. That is
    rl-zoo's A2C layout (8 environments × 8 steps on Pendulum), which `configs/pendulum_actor_critic.yaml` uses
    since 2026-11-12.
  - PPO (both kinds) needs `update_every` with several environments, and `rollout_steps` a multiple of
    `update_every × num_envs` (SB3's `n_steps × n_envs`; CartPole with 4 environments: `update_every: 64` for
    256). It buffers every segment of a window and trains only at the end of a call, so each rollout is data its
    current weights collected and its probability ratio starts at 1. Whole episodes handed over one at a time
    would be trained on after updates their steps did not see, with the ratio blind to it, so PPO refuses
    several environments without `update_every`; with one environment it still refuses `update_every`.
- Refused, with an error naming the reason: DQN, DDPG, TD3 and SAC; REINFORCE and the discrete Actor-Critic with
  `update_every`; a training environment that renders (`--render`, `--record-video` or a `render_mode`); and a run
  without an evaluation environment (direct `Trainer` callers). `record.py` and `robustness.py` evaluate one
  environment from such a config.

### Curriculum

`environment.curriculum` trains through easier settings first. The `environment` section stays the target: the
evaluation environment is built from it as always, so evaluation and its greedy episodes play the hardest settings.
`start` gives the easiest value of any schedulable setting the section turns on (`obs_noise_std` on every
challenge; `action_noise_prob` or `action_noise_std` and `domain_randomization` on CartPole, Pendulum and the two
Navigation ids). A start
randomization may name some of the target's parameters; the others stay at their target range. Before each
training episode one difficulty d, from 0 to 1, sets every scheduled setting to `(1 - d) * start + d * target`, and
moves a randomization range's two ends separately.

| `mode` | Keys | Difficulty |
| :--- | :--- | :--- |
| `linear` | `episodes` | episodes done / `episodes`, capped at 1 |
| `step` | `episodes`, `stages` | `stages` equal steps over `episodes` |
| `reward_threshold` | `stages`, `threshold`, `window`, `min_episodes_per_stage` | one stage up when the average training reward of the stage's last `window` episodes reaches `threshold`, after at least `min_episodes_per_stage` (no fewer than `window`) at that stage; it never falls |

The 10-episode metrics records carry `curriculum_difficulty` (and `curriculum_stage`) of the last episode trained,
the log says when a stage advances, and a run that ends below difficulty 1 warns. The solve rule is unchanged, but
its training average then mixes difficulties, so quote a curriculum run's greedy evaluation at the target as well.
A run with a curriculum resumes only with the same one. `record.py`, `export.py` and the benchmark's evaluation
build the target and ignore the curriculum; `benchmark.py` trains each run through its config's curriculum, and
its report names each agent that did.

### Robustness of a Trained Agent

`robustness.py` plays a checkpoint greedily with one setting changed at a time, to show how far outside its training
the policy holds up:

```bash
python robustness.py --config configs/cartpole_ppo.yaml --checkpoint checkpoints/cartpole/ppo/agent_episode_600.pt --sweep length=0.25,0.5,1.0,2.0 --sweep obs_noise_std=0,0.05,0.1 --report <scratch>/robustness.md
```

Each `--sweep SETTING=V1,V2,...` names a noise setting the challenge's wrapper can schedule (`obs_noise_std`;
`action_noise_prob` on CartPole and Navigation-v0, `action_noise_std` on Pendulum and NavigationContinuous-v0) or a
parameter it can randomize (CartPole `gravity`, `masscart`, `masspole`, `length`; Pendulum `g`, `m`, `l` or their long
names; Navigation `wheel_slip`, `sensor_noise_std`, `dropout_prob`, `num_obstacles`), one `--sweep` per setting.
Every value gets a new evaluation environment built from the config's `environment` section, with the noise level
set or the parameter pinned to that value (other randomized parameters keep their ranges), and plays `--episodes`
greedy episodes (default 20). Episode i of every row resets with the same seed, so the start states are paired;
noise draws are not once a pinned parameter adds a draw at each reset. The first row is the config's own target.

Each row says whether the value is inside the range the agent trained on: the config's value without a curriculum,
or from the curriculum's start to the difficulty the run reached, replayed from the trainer file beside the
checkpoint (the configured start to target when there is none). A config whose curriculum differs from the one in
the trainer file, or that has none where the run had one, is refused, as a resume refuses it. The table gives mean
and spread of the greedy reward, mean length, the share of episodes whose reward reached the solve threshold (the
"Reward ≥ threshold" column) and, for an environment that reports `is_success` (Navigation), the share that succeeded
("Success"). It is printed; `--report` also writes it as Markdown, and nothing is written without it. A checkpoint
from the PyTorch backend loads into the NumPy agent, so no PyTorch is needed.

## Environments and checkpoints

### Environment Wrapper

The `CartPoleEnv` class wraps Gymnasium's CartPole-v1 environment, `PendulumEnv` wraps Pendulum-v1, `AcrobotEnv`
wraps Acrobot-v1, `MountainCarEnv` wraps MountainCar-v0 and MountainCarContinuous-v0, `LunarLanderEnv` wraps
LunarLander-v3 and LunarLanderContinuous-v3, `BipedalWalkerEnv` wraps BipedalWalker-v3 and `InvertedPendulumEnv` wraps
InvertedPendulum-v5 and InvertedDoublePendulum-v5, `HopperEnv` wraps Hopper-v5, `HalfCheetahEnv` wraps
HalfCheetah-v5, `ReacherEnv` wraps Reacher-v5 (observation noise only for those eight), `TaxiEnv` wraps Taxi-v4 (its
state as a 500-entry one-hot, observation noise, and `action_mask: false` to hide the environment's
`info["action_mask"]`; [the challenge page](learn/challenges/taxi.md)), and `NavigationEnv` wraps this project's
Navigation-v0 and NavigationContinuous-v0 ([the challenge page](learn/challenges/navigation.md)). All twelve subclass
`rl_core.environments.BaseEnvWrapper`, which owns seeding, observation noise and episode statistics. They provide:

- Episode tracking and statistics
- Standardized interface for training pipeline
- Easy monitoring and logging integration

Every challenge's `environment` section but Taxi's also takes `frame_stack`, `mask_velocity` and `frame_deltas`,
applied by the base after the observation noise (Taxi's state is fully observed); Navigation refuses
`mask_velocity: true`, as its observation holds no velocity of
the robot's state. `mask_velocity: true` zeroes the velocity entries and keeps the observation's length,
as rl-zoo's `MaskVelocityWrapper` does. `frame_stack: K` joins the last K observations, oldest first, into one vector;
at a reset the first observation fills every slot. `frame_deltas: true` gives that stack as its newest frame followed by
the differences between consecutive frames, newest first: the same entries, but a velocity hidden in the small change
between frames becomes an input of its own. Agents size themselves from the stacked space, so a checkpoint trained with
these keys must be played back (`record.py`) or resumed with the same `environment` section. Checkpoints record the
keys, and loading one under other values stops with an error naming each key with its saved and current value;
checkpoints saved before 2026-11-02 hold no record and load unchecked. On masked CartPole, PPO with `frame_stack: 4`
recovers much of what masking takes away but does not solve (CHANGELOG.md, 2026-11-01). With `normalize_observations:
true` in the agent's config it solves on 4 of 5 seeds and holds on 2, and with `frame_deltas: true` as well on 5 of 5,
holding on all 5 (CHANGELOG.md, 2026-11-02).

### Training Pipeline

The `Trainer` class orchestrates the training process:

- Episode collection and management
- Agent policy updates
- Evaluation and checkpointing
- Metrics logging

## Development

### Running Tests

Run the test suite:

```bash
pytest -q
```

Run it on four workers (pytest-xdist; 236.6 s against about 415 s serial on the Windows PC, 2027-01-01):

```bash
pytest -q -n 4
```

Run tests with coverage as CI does (`-n auto` starts one worker per CPU the machine reports: 4 on CI's runner, 32 on
the Windows PC, so locally use `-n 4`; `--durations=25` lists the slowest tests):

```bash
pytest -n auto --durations=25 --cov-report=xml --cov-branch --cov-fail-under=90
```

### Code Formatting

Format code with Ruff:

```bash
ruff format .
```

### Linting

Check code quality with Ruff:

```bash
ruff check .
```

Fix auto-fixable issues:

```bash
ruff check --fix .
```

### Type Checking

Run type checking with mypy:

```bash
mypy
```

### Security Scanning

Run security checks with Bandit:

```bash
bandit -r packages/ benchmark.py -ll
```

### Markdown Linting

Lint markdown documentation:

```bash
npx --yes markdownlint-cli@0.39.0 '**/*.md' --ignore node_modules   # the version in ci.yml's MARKDOWNLINT_CLI_VERSION
```

### CI/CD

Every pull request runs two jobs in `ci.yml`, which are the required status checks, plus CodeQL:

- **Checks**: Ruff lint and format, MyPy, Bandit, the pylint duplicate-code audit, markdownlint, the Markdown link
  check and the Ruff check of the Markdown's Python blocks (both `scripts/check_doc_links.py`), the teaching-page
  source and docs-media check (`scripts/check_doc_sources.py`), and a check that the workflow list in the README is
  current
- **Unit Tests**: pytest with branch coverage (90% minimum) and the Codecov upload
- **Packages** (not required): builds the five distributions, installs each wheel in a fresh environment and
  imports it (`scripts/release.py smoke-all`; `rl-navigation` may load only NumPy, `rl-hardware` and `rl-ros` only
  NumPy and `rl_navigation`), and runs the robot-side tests from the rl-navigation and rl-ros wheels alone on their
  NumPy floor (1.26)
- **CodeQL**: security analysis, also on every push to `develop` and weekly

A pushed tag `<dist>-v<version>` runs `release.yml`, which drafts that distribution's GitHub Release
([releasing.md](releasing.md)).

A pull request that changes only `docs/**` or Markdown files (outside `packages/` and `tests/`) skips the Python
steps but still reports both checks; markdownlint, the link check and the workflow-list check always run. A new
push to a pull request cancels its older run. Weekly Maintenance re-runs `ci.yml` on `develop` every Monday.

Every action is pinned to a commit SHA, every workflow has a read-only token (CodeQL's results upload and
`release.yml`'s draft release are the two writes), and no workflow reads a secret other than `CODECOV_TOKEN` or calls a
paid LLM API.
`tests/test_ci_policy.py` fails when a workflow breaks any of these rules. Dependabot opens one grouped pull
request per week for pip and one for GitHub Actions.

### Local Development Tools

Pre-commit hooks are available for local development. Install them with:

```bash
pip install -r requirements-dev.txt -c requirements-lock.txt
pre-commit install
```

The Ruff, mypy and Bandit hooks run this environment's tools (`language: system`), at the lock's versions, as CI does:
commit from the activated `.venv`.

The pre-commit hooks will automatically run:

- Code formatting (Ruff)
- Linting checks (Ruff)
- Type checking (MyPy)
- Security scanning (Bandit)
- Markdown linting (markdownlint)
- File validation (trailing whitespace, YAML/JSON syntax, etc.)
