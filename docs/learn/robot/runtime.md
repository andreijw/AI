# The runtime: one loop for the virtual robot and the real one

A robot program is a loop: read the sensors, decide, drive, and wait for the next tick. If each program writes its own,
then the loop tried on the virtual robot is not the loop that runs on the motors, and the questions that matter for
safety (what happens when a tick is late, when two sources want the wheels, when the program ends) are answered again
each time, differently. `rl_hardware.runtime` writes the loop once. This page is about what it asks of the code inside
it, and how several sources share one drive.

```mermaid
flowchart LR
    Bundle["HardwareBundle: drive, sensors, lights"] --> Sensors["Sensors: what is new this tick"]
    Sensors --> Step["RobotStep.step"]
    Step --> Outputs["Outputs: this tick's requests"]
    Outputs --> Bundle
    Virtual["run_virtual: virtual clock"] --> Step
    Robot["run_robot: wall clock"] --> Step
```

## One step function

The code that decides is a `rl_hardware.runtime.contract.RobotStep`: one method that takes the tick's time and the
`rl_hardware.runtime.contract.Sensors`, and returns `rl_hardware.runtime.contract.Outputs`. It reads no clock and
touches no hardware. That restriction is the point: what comes out follows from what went in, so the same step runs on
the virtual robot, on fakes in a test and on the robot, and a test can hand it any moment it likes, a stale scan or a
halted drive, without arranging for one to happen.

`Outputs` are requests for this tick, not state: a command, a halt, a resume, lights, actuators, a sound. The robot's
parts are a `rl_hardware.runtime.hardware.HardwareBundle` in which only the drive is required, so a robot without a
lidar or a speaker runs the same loop, and a request for a part it lacks is counted and warned about, not an error.

Two runners call the step. `rl_hardware.runtime.runner.run_virtual` advances the virtual world from one tick to the
next, on one thread. `rl_hardware.runtime.runner.run_robot` waits on the wall clock and turns the signals that would end
or suspend the program into an exit that stops the motors. Inside a tick the order is fixed, and two of its choices
show why it is written once. One sonar is read per tick, in turn, because sonars fired together hear each other's
echoes. A tick that ends after the next deadline skips the deadlines it passed rather than running them late in a
burst, and reports the overrun. The exact order is in
[ARCHITECTURE.md](../../../ARCHITECTURE.md#design-principles), and the step's contract with an example in
[the usage page](../../usage.md#the-robot-runtime-one-step-on-the-virtual-robot-and-the-robot).

The step has run on the virtual robot and on fakes. It has not yet run on the real robot under `run_robot`
(TESTING.md `RT-1`).

## Several sources, one drive

The arrow keys, an exploring step and voice all want the wheels. Letting each call the drive would make the outcome
depend on who happened to call last. `rl_hardware.runtime.arbiter.ArbiterStep` is itself a step over named sources,
each a step of its own: their outputs are only requests, and `rl_hardware.runtime.arbiter.Arbiter` decides which halt,
resume and command reach the drive.

```mermaid
flowchart LR
    Keys["KeySource: user"] --> Arbiter["Arbiter"]
    Voice["VoiceSource: user"] --> Arbiter
    Task["Executive over SlamSession: autonomy"] --> Arbiter
    Arbiter --> Drive["DifferentialDrive"]
    Arbiter --> Lines["Decision lines"]
```

The sources in the picture are `rl_hardware.virtual.keys.KeySource`, `rl_hardware.voice.source.VoiceSource` and a
`rl_hardware.runtime.executive.Executive` over a `rl_hardware.runtime.explore.SlamSession`, deciding through to the
`rl_hardware.drive.DifferentialDrive`. The rules are few, and each answers a way of going wrong:

- **A stop wins**, from any source, over anything asked for in the same tick. It then holds under its source's name,
  and only that source or one of higher priority lifts it. Otherwise whoever spoke next would undo a stop without
  knowing it was there: the keys can lift the explorer's stop, and not voice's.
- **Priority decides who drives.** A person ranks above autonomy (there is also a rank for reflexes, above both, which
  no source uses yet). A source holds the drive while it keeps asking, so falling silent hands it back.
- **Equal ranks do not trade the drive every tick.** It changes hands when a source starts asking or changes its
  command, and the one that lost it has to ask anew, so an old command does not come back to life by itself
  (CHANGELOG.md, 2026-12-23).
- **Voice's moves are leases.** A spoken "forward" is one instant, so voice asks for the drive for a limited time and
  then falls silent; a key's speed, by contrast, is asked for until it is changed
  ([Voice](voice.md) explains why).
- **Every change and every refusal is recorded** with its source and reason, as a
  `rl_hardware.runtime.arbiter.Decision`. When a robot ignores you, the question is why, and the answer is a line in
  the terminal.

A stop that must not wait for a tick (voice's) posts an event to the run, then halts the drive itself. The runner
reads the drive's halt latch before it drains those events, so a halt the step sees always arrives with its reason.
When the order was otherwise, a key press on that tick could lift a spoken stop as a halt nobody had ordered, and the
explorer drove on (CHANGELOG.md, 2026-12-23). The full rules are in
[the usage page](../../usage.md#the-command-arbiter-several-sources-one-drive).

![The explorer, the keys and voice sharing one drive](../../images/virtual_arbiter.gif)

*The explorer drives; a spoken turn takes the drive from it and hands it back; a spoken "stop" halts the robot, and
the keys' Home cannot lift it; "robot resume" gives the drive back to the explorer; then the arrow keys take a second
spoken turn over (TESTING.md `VR-12`).*

## Outputs that take time

A blink and a chime last longer than a tick, and a step may not wait. The step only asks, once, and the runner advances
what was asked for on every tick: a `rl_hardware.led.Pattern` is played by a
`rl_hardware.runtime.lights.PatternPlayer`, and a sound by a `rl_hardware.runtime.sound.SoundPlayer`. Neither needs a
thread, which the single-threaded virtual robot could not give them. The price is resolution: a pattern step shorter
than the tick is seen only if a tick falls in it, and the runner warns about such a pattern. A speaker that fails is
counted and never stops the run, since a lost beep must not stop a robot
([Sound](sound.md)).

## How this relates to the ROS 2 nodes

The repository has a second way onto a robot, `rl_ros.nodes`, which runs the navigation stack as ROS 2 nodes. It does
not use this runtime, and `rl_ros` does not depend on `rl_hardware`. The two share the idea: the navigator node's logic
is `rl_ros.navigator_core.NavigatorCore`, which never reads a clock, so it is tested without ROS. The difference is who
owns the motors. The navigator publishes velocity commands and leaves the base to a driver, which must stop by itself
when the commands stop coming, because a killed navigator sends no zero (CHANGELOG.md, 2026-12-10). The runtime owns
the drive, so its stops are its own business: [Export to a robot](../navigation/export-to-robot.md) covers the ROS
side.

## Try it

With the `virtual` extra, this plays the packaged key script on the virtual robot with no window, and prints the
arbiter's lines as the keys take, halt and resume the drive (on Windows the interpreter is `.venv\Scripts\python`):

```bash
.venv/bin/python -m rl_hardware.virtual --demo --headless
```

Continue with [Stopping](stopping.md): every way this robot stops, and which of them have been tried on a robot.
