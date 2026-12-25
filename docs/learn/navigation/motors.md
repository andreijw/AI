# Motors: from a wheel speed to a duty, and calibrating the wheels

The planner and the policies of this track ask the robot for a forward speed and a turn rate. A motor board knows
neither: it is told a *duty*, the share of the supply's power to send to a motor, signed for the direction. Between the
two sit the drive's kinematics, which turn the request into two wheel speeds, and a model of each motor, which turns a
wheel speed into the duty that gives it. This page is about that model: what a real gearmotor does with a duty, how its
numbers are measured with the robot's wheels lifted, and how the whole measurement can be rehearsed on a simulated
motor board before the board is on the robot.

```mermaid
flowchart LR
    Cmd["forward speed v, turn rate omega"] --> Drive["DifferentialDrive: two wheel speeds"]
    Drive --> Model["speed_to_duty: dead zone, gain, inversion"]
    Model --> Board["MotorPlate: SPI frames"]
    Board --> Motor["motor and wheel"]
    Motor -. "spins counted, wheels lifted" .-> Log["spins.csv"]
    Log --> Fit["drive_calibration: a line per wheel and direction"]
    Fit --> Settings["[drive] settings: DriveParams"]
    Settings --> Model
```

## What a motor does with a duty

A duty is not a speed. Below some duty the motor's torque does not beat the gearbox's friction and the wheel does not
turn at all: that is its **dead zone**. Above it, with no load, the speed rises roughly in a straight line up to the
wheel's top speed at full duty. A wheel at rest needs a little more than the dead zone to start, because static friction
is larger than the friction of a turning wheel: that extra is its **breakaway**, and once turning the wheel keeps going
down to the dead zone. No two motors match: each wheel, and each direction of each wheel, has its own dead zone and top
speed. And a motor wired or mounted the other way turns backward for a positive duty: it is **inverted**.

`rl_hardware.wheel_model.WheelTruth` is that description for a simulation: one `rl_hardware.wheel_model.MotorModel`
line per sign of duty, the inversion, and the breakaway margin, with the state the breakaway needs (whether the wheel is
turning already). The simulated wheels below are two of them, with dead zones and top speeds that differ by wheel and by
direction and the right wheel inverted (`rl_hardware.motorplate_sim.DEFAULT_WHEELS`) (CHANGELOG.md, 2026-12-08).

![Wheel speed against duty for two simulated wheels, one inverted](../../images/motor_model.png)

In the figure the grey band is each wheel's dead zone, where it does not turn. The orange bands just outside it are the
breakaway: a wheel ramped up from rest (dashed) stays still across them and starts only at the orange dot, while a wheel
already turning follows the blue line right down to the dead zone. The right wheel's line falls instead of rising: it is
inverted.

```mermaid
stateDiagram-v2
    [*] --> Still
    Still --> Turning: |duty| at least dead zone + breakaway
    Turning --> Still: |duty| at or below the dead zone
    Turning --> Turning: speed follows the line
```

## Undoing the model: from a speed to a duty

The drive wants each wheel to turn at a speed `s`, so it inverts the line. `rl_hardware.drive.speed_to_duty` writes
`duty = sign(s) (dz + (1 - dz) |s| / max)` for a wheel with dead zone `dz`: any speed at all is asked for with at
least the dead zone, so the wheel never sits in it, and full speed is full duty. Each wheel has its own dead zone
(`left_dead_zone`, `right_dead_zone`), a `<side>_inverted` flag flips its sign, and a gain trims the faster wheel down
to the slower one, whose top speed is the drive's `max_wheel_speed`: ask both wheels for the same speed and the robot
drives straight. The drive has one model per wheel, not per direction, so each wheel takes the cautious direction: the
larger of its two dead zones and the smaller of its two top speeds (`rl_hardware.drive_config.wheel_settings`, then
`rl_hardware.drive_config.drive_settings` for the pair).

## Measuring it with the wheels lifted

Those numbers are measured, not guessed. With the robot on a stand and its wheels off the ground, each wheel is spun at
a set duty for a set time while someone counts its revolutions, and the counts give speeds. The procedure is
`TESTING.md` `MOT-2`, with the tool `python -m rl_hardware.motorplate_cli spin`:

1. **Breakaway first.** `spin --breakaway` steps the duty up from rest until Ctrl-C says the wheel moved, each way.
   It tells where the counted spins can start.
2. **Then spins.** `spin --duty d --seconds 10` ramps up from rest (no full-duty start, whose stall current is the
   largest), lets the wheel settle, then says when to start and stop counting. Every tenth of duty from just above the
   breakaway up to full, each way, each wheel: at least five duties that turn the wheel, which is what an interval
   needs (TESTING.md `MOT-2`).
3. **Signed counts.** A count is positive when the wheel turned the way that would move the robot forward, whatever the
   duty's sign. That is how the fit finds an inverted wheel.

The log is a CSV file with one row per spin and per breakaway, and `python -m rl_hardware.drive_calibration` fits it.

## The fit

For each wheel and each sign of duty, `rl_hardware.drive_calibration.fit_spins` fits a straight line through the spins
that turned the wheel, `|speed| = a |duty| + c`, by least squares (`rl_hardware.line_fit.fit_line`). Where the line
reaches zero, `dz = -c / a`, is the dead zone (`rl_hardware.line_fit.LineFit.root`, with a delta-method interval), and
the line at full duty, `max = a + c`, is the top speed (`rl_hardware.line_fit.LineFit.at`, with a mean-response
interval). The two directions are fitted apart: one line through signed speeds would lay their opposite intercepts on
top of each other and lose the dead zone. Spins that did not turn the wheel are left out of the line, and the largest of
them is reported beside it, as is the breakaway. A wheel whose speed does not rise with the duty, or that turned both
ways for one sign, is refused rather than fitted. The report ends with the `[drive]` lines for the robot's settings
file, which `rl_hardware.drive_config.load_drive_config` reads (CHANGELOG.md, 2026-12-08).

## Rehearsing it on a simulated motor board

All of this can be done before the board is on the robot. Add `--simulate` to every `motorplate_cli` command and the
real driver runs against `rl_hardware.motorplate_sim.SimulatedPlate`: the board simulated at its pins, with the
simulated wheels on channels 2 and 3. Nothing on the header is touched. The tool prints `SIMULATED` first, waits in real
time (`rl_hardware.fake_gpio.PacedClock`) unless given `--fast`, and does for you what you cannot do for a simulated
wheel: `spin` prints the count a person would make (to a quarter turn, give or take a small error, from a printed seed),
and `spin --breakaway` presses Ctrl-C itself a moment after the wheel starts (TESTING.md `MOT-0`). Then
`drive_calibration --compare-simulated` puts each fitted value beside the truth it was made from:

```bash
.venv/bin/python -m rl_hardware.motorplate_cli spin --channel 2 --duty 0.6 --breakaway --yes-wheels-lifted --simulate
.venv/bin/python -m rl_hardware.motorplate_cli spin --channel 2 --duty 0.5 --seconds 10 --yes-wheels-lifted --simulate
.venv/bin/python -m rl_hardware.drive_calibration --spins spins.csv --wheel-diameter 0.065 --compare-simulated
```

![A rehearsed calibration: the counted spins, the fitted lines on the truth, and each fitted dead zone with its
interval](../../images/motor_calibration.png)

The figure is one such rehearsal, made through the same tools: every spin of `MOT-2` on both simulated wheels, the
fitted lines lying on the dotted truth, and each fitted dead zone with its 95 % interval around the true value (the
black tick). The counting error is what gives the intervals their width; a breakaway can come out one step high because
the board rounds the duty to its 10-bit speed (TESTING.md `MOT-0`).

A rehearsal checks the procedure, the tools and the arithmetic. It cannot check the board: the simulated board does what
the vendor's library says the real one does, including taking a direction change while running, which `MOT-2` still
has to observe; it has no inertia, and the timing of the Jetson's write loop is not rehearsed either.

## What has not been done

No wheel of the robot has been calibrated yet. `MOT-1` (the board answers) and `MOT-2` (the wheels-lifted calibration)
are written and rehearsed, not run on the robot, and the floor runs that check the unloaded speeds against the ground
and fit `wheel_base` are the next piece of the open item "Motor driving" in [docs/roadmap.md](../../roadmap.md). Until
then the drive's settings in the simulator are placeholders, as the sensors' are.

Continue with [The virtual robot](../robot/virtual-robot.md), the first page of the robot section: the drivers of this
track on a simulated robot, and the software that drives it.
