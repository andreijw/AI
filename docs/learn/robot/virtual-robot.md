# The virtual robot: the robot's own code, on a simulated body

The navigation track ends with code that wants a robot: a drive that takes a forward speed and a turn rate, sensors to
read, lights to switch. Trying that code first on real motors means that a mistake costs a collision, and that nothing
can be tried before the parts are wired. The virtual robot is a generic two-wheeled base in MuJoCo, in a room of the
navigation simulator, with the parts emulated behind the interfaces the drivers use on the robot. This page is about
what it emulates, why it is built that way, and what its results do and do not say.

```mermaid
flowchart LR
    Clock["VirtualClock: one time for all"] --> World["MuJoCo: base, wheels, room"]
    Clock --> Drive["DifferentialDrive"]
    Drive --> Board["FakeMotorBoard"]
    Board --> World
    Sonar["HcSr04"] <--> Chip["FakeChip"]
    Led["Led"] --> Chip
    Chip <--> Device["HcSr04Device"]
    World --> Lidar["VirtualLidar"]
    World --> Encoders["VirtualEncoders"]
```

## The real drivers, on fakes at their pins

The usual shortcut is a simulator with its own API: a `set_speed` call that moves the model. Code written against it
has to be rewritten for the robot, and the drivers, where the timing mistakes live, are never exercised. Here the fake
is put lower down, at the pins and the motor board. `rl_hardware.drive.DifferentialDrive` writes duties to a
`rl_hardware.fake_motors.FakeMotorBoard`, and the virtual wheels turn from those duties.
`rl_hardware.hcsr04.HcSr04` raises its trigger line on a `rl_hardware.fake_gpio.FakeChip`, where a
`rl_hardware.hcsr04_device.HcSr04Device` answers with echo edges, and `rl_hardware.led.Led` writes a line that
colours a part of the model. `rl_hardware.virtual.robot.VirtualRobot` puts these together, and
`rl_hardware.virtual.hardware.SimHardware` hands them to the runtime (the [next page](runtime.md)) as one bundle.

The lidar and the wheel encoders are different, and worth knowing apart: there is no lidar or encoder driver in the
repository yet, so `rl_hardware.virtual.sensors.VirtualLidar` and `rl_hardware.virtual.sensors.VirtualEncoders` stand
where one would. The lidar casts its beams into the room's flat plan from the base's true pose, and the encoders
report the travel of the physics' wheels with the navigation simulator's encoder noise. The lidar and the sonars see
that plan, not MuJoCo's geometry, so a sensor's height and tilt are not modelled.

## One clock

A robot's code waits: a sonar waits for its echo, and the drive ticks on a thread while it does. A simulator that
advances only when asked cannot show what happens during the wait, and one that runs on the wall clock cannot be
repeated. So one `rl_hardware.fake_gpio.VirtualClock` is the time of everything: the physics step and the drive's tick
are actions scheduled on it, and a driver that sleeps on it runs the world on as it waits. A run does not depend on the
machine's speed, so a headless run goes as fast as it can and the viewer paces the same run for a person watching. The
cost is a rule: everything runs on one thread, and a scheduled action must never call a driver, since the clock cannot
be run from inside itself.

## Why the wheels had to hold the ground

The first model's wheels slipped. A wheel's inertia was tiny beside what its motor applied in one physics step, so the
floor's push moved the robot while the wheel hardly responded: the robot ran ahead of its wheels whenever the drive
ramped or reversed, and the wheel angles were useless as odometry. The fix gave each wheel joint the inertia of the
motor and gears, a plausible value and not a measured one, and a test now holds the slip down
(CHANGELOG.md, 2026-12-14). The lesson is that a simulated robot can look right in the viewer while the one signal that
localisation depends on is wrong. It also reaches anyone bringing a model of their own: `--check-model` notes a wheel
joint that has no such inertia.

## Your own robot's model

The packaged base is a stand-in. `rl_hardware.virtual.world.build_world` also takes a MuJoCo model of your own, meshes
from a CAD export included, and refuses one that breaks the rules with a `rl_hardware.virtual.world.RobotModelError`
that lists the problems. The rules are written once, in that module's docstring, and
[Driving your robot's model](../../external-robot-model.md) walks through writing, checking and driving a model.

A robot is more than its model: it has a step of its own, which decides what it does, and parts the stand-in lacks, such
as a head that pans. `rl_hardware.virtual.launch.launch_robot` runs those in the same viewer, headless or recorded. It
is given one function that puts the robot together from the simulated hardware, so that function is the only code that
knows about the simulation, and the step that ran here is the one that runs on the robot
([Running your robot's own step](../../external-robot-model.md#6-running-your-robots-own-step)).

## Driving it, and keeping a record

The viewer's keys drive the robot. A key script presses them at set virtual times, so a drive can be repeated exactly
and reviewed as a diff ([Key scripts](../../usage.md#key-scripts)), and `--record` renders a run to a video without a
display, so a robot with no screen can still show what it did
([Recording](../../usage.md#recording-the-virtual-robot)).

## What the judged exploration says

With `--explore` the virtual robot maps a room with the track's [SLAM](../navigation/slam.md) and
[explorer](../navigation/exploration.md), on the virtual lidar and encoders. Whether that works was judged once, on
rooms never read before, from a frozen copy of the code, against gates registered beforehand: rooms that have been
looked at during tuning say little about the next one. On the judged run of 100 rooms the robot touched nothing and
finished every room, and the error of SLAM's pose stayed inside its bound, but coverage met its target in one room
fewer than required, so three of the four gates pass
([report](../../benchmarks/virtual_exploration_results.md)).

The maintainer then closed the work on SLAM's accuracy with two gates missed, without moving either bound: this coverage
gate, and a time gate of the exploration comparison on the flat simulator (CHANGELOG.md, 2026-12-19). A missed gate that
is written down is more use than a gate moved to fit the result. What is left is in the [roadmap](../../roadmap.md). On
the tuning rooms most of the coverage missed was free floor beside walls that the 5 cm map drew too thick (the judged
rooms were not diagnosed). SLAM's map is now 2.5 cm, and on the tuning rooms coverage met its target in 47 of 48 against
44, with no contact; on 100 fresh rooms it met it in 95, the number required, and all four gates pass (CHANGELOG.md,
2026-12-25 and 2026-12-31). None of it says how a real robot would do: the sensors' noise and the motors are assumed,
not measured.

![The virtual robot exploring a room](../../images/virtual_explore.gif)

*The virtual robot explores a room. The inset at the top right is the map SLAM has built so far: free cells white,
occupied cells dark, cells never seen grey. It was recorded on the 5 cm map SLAM drew before its 2.5 cm one
(CHANGELOG.md, 2026-12-31).*

## Try it

With the `virtual` extra ([installation](../../usage.md#the-virtual-robot)), this explores a room to the end with no
window, as fast as the machine allows (on Windows the interpreter is `.venv\Scripts\python`):

```bash
.venv/bin/python -m rl_hardware.virtual --explore --headless --seed 1
```

Continue with [The runtime](runtime.md): the one loop that runs this robot and is meant to run the real one.
