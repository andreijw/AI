# The simulator and its sensors

The navigation track teaches the steps between "a robot with wheels and range sensors" and "a robot that drives itself
to a goal", in the order a robot does them: sense, estimate where it is, map what it sees, plan a path, act. This page
is the first step. It describes the simulated robot and the sensors and encoders whose noise every later step has to
live with. You come to it after the [Navigation-v0 challenge](../challenges/navigation.md), where a reinforcement
learning agent drives this robot from raw readings; the rest of the track builds the classical alternative, one
library module a page, and ends with how a trained policy reaches a real robot.

```mermaid
flowchart LR
    Sim["rl_navigation.sim: World, sensors, WheelOdometry"] -->|"ranges, wheel travel"| Est["estimation: pose"]
    Est -->|"pose"| Map["mapping: occupancy grid"]
    Sim -->|"ranges"| Map
    Est -.->|"no known map"| Slam["slam: pose and landmarks"]
    Map --> Plan["planning: A* and pure pursuit"]
    Plan -->|"v, omega"| Sim
    Pol["trained policy"] -->|"v, omega"| Sim
    Pol -.->|"export"| Robot["the Jetson"]
```

| Step | Page | Module |
| :--- | :--- | :--- |
| Sense | this page | `rl_navigation.sim` |
| Estimate the pose | [Estimation](estimation.md) | `rl_navigation.estimation` |
| Map | [Mapping](mapping.md) | `rl_navigation.mapping` |
| Estimate pose and map together | [SLAM](slam.md) | `rl_navigation.slam` |
| Plan and follow | [Planning and control](planning.md) | `rl_navigation.planning` |
| Reach the robot | [Export to the robot](export-to-robot.md) | `rl_core.export` |

## The simulator

`rl_navigation.sim` is a 2D robot simulator in pure NumPy. It imports neither Gymnasium nor `rl_core` (a subprocess
test holds that boundary), so the estimation, mapping and planning modules, and a real robot, can import it
(CHANGELOG.md, 2026-11-04). It holds an `rl_navigation.sim.Arena` of walls, circles and boxes; batched ray casting
(`rl_navigation.sim.cast_rays`); swept-disc collision; an occupancy grid; batched unicycle kinematics on the exact arc
(`rl_navigation.sim.kinematics.unicycle_step`); range sensors with an HC-SR04 and a lidar preset; a seeded layout
generator (`rl_navigation.sim.generate_layout`) that checks a path from start to goal exists; and a
`rl_navigation.sim.World` that steps the robot with wheel slip. One robot step with a sonar read runs at about 1,700 a
second on the Jetson's CPU (CHANGELOG.md, 2026-11-04).

The robot is a disc and a *unicycle*: a command is a forward speed `v` and a turn rate `omega`, and a differential-drive
base turns the two into a left and a right wheel speed. `World.step(v, omega, rng)` executes the command for one step
of `dt` seconds and returns a `rl_navigation.sim.Motion`: the command as the wheels actually did it, after slip, and
whether the move collided. A collision is a swept test along the step's chord, so a thin obstacle
is not skipped; a blocked move leaves the robot where it was, though the wheels turned.

**Wheel slip.** `World(wheel_slip=...)` is the largest fraction of a command lost to slip, in [0, 1]: each step scales
the forward speed and the turn rate by `1 - wheel_slip * u`, with `u` drawn uniformly from 0 to 1 for each of them. The
same command does not repeat exactly, and the pose after a step is not the pose the command promised. The navigation
environment can randomize the slip (and the sensor noise, the dropout and the obstacle count) over a range at every
reset, so an agent does not learn one robot's quirks (CHANGELOG.md, 2026-11-05; see [the challenge
page](../challenges/navigation.md#observation-action-and-reward)). Nothing in the simulator
tells the robot about slip. It shows up only as dead-reckoning drift, which is the reason [estimation](estimation.md)
exists.

## Range sensors

A sensor is a set of mounts at fixed angles to the robot's heading. Each mount reads the nearest surface inside its
cone, cast as `rays_per_cone` rays spread across the cone's full width (one ray for a lidar beam). The contract is the
same for the simulator and for a driver on the robot: a scan is an `(N,)` array of metres in mount order, within
`[min_range, max_range]`, reading exactly `max_range` when no echo returns. A hardware driver that replaces
`rl_navigation.sim.RangeSensor.read` must return the same.

**The HC-SR04** (`rl_navigation.sim.hc_sr04`) is the cheap ultrasonic sonar a hobby robot carries: five of them, facing
0, ±30 and ±60 degrees, on the perimeter of the 0.1 m robot, so readings are measured from its edge. The datasheet gives
a range of 2 cm to 4 m and a measuring angle of 15 degrees; the datasheet does not say whether that is the full or the
half angle, and the model takes the full cone, cast as 5 rays. The noise (0.01 m) and the dropout probability (0.02) are
not in the datasheet: they are placeholders until the real sensor is calibrated (CHANGELOG.md, 2026-11-04). Five
readings at 30 degrees apart see little of a room, and a 15 degree cone smears a thin object into a wide one.

**The lidar** (`rl_navigation.sim.lidar`) is a scanning range finder at the robot's centre: `num_beams` single-ray
beams over a full circle by default (64), 0.05 to 4 m, noise 0.01 m and no dropout unless asked. The figures are generic
placeholders, not those of a particular lidar (CHANGELOG.md, 2026-11-04). The robot will carry a 360° lidar at about 1°
per beam (the maintainer's decision, 2026-11-09), so the SLAM evaluation uses `lidar(num_beams=360)` (see
[SLAM](slam.md); CHANGELOG.md, 2026-11-10).

**Noise and dropout.** A reading carries Gaussian noise of standard deviation `noise_std`, and with probability
`dropout_prob` a reading is lost and reads `max_range`, as if nothing were there. `noise_std` and `dropout_prob` are
defaults: `RangeSensor.read` takes either as an argument, so an environment that randomizes them passes its own values
and the sensor stays the single source of truth. Every estimator and the mapper decide whether a reading carries a range
by one rule, `rl_navigation.sim.usable_readings`: `min_range < z < max_range`. A dropout, a driver's NaN, "nothing
within range" and a reading clipped at `min_range` are all unusable, and NaN is never usable (CHANGELOG.md, 2026-11-09).

**How a sonar really sees.** The cone model above is what the estimators assume. A physical model of the HC-SR04
(`rl_navigation.sim.ultrasound` and `rl_navigation.sim.echoes`) shows how a real sonar differs, and it is what a driver
and a calibration are tested against before a sensor is wired (CHANGELOG.md, 2026-11-30). It is not used by
`hc_sr04()` or any environment; the opt-in sensor below and the simulated module read it. A simulated module at its
pins, `rl_hardware.hcsr04_device.HcSr04Device`, puts that model behind the same trigger and echo lines a
driver sees (see below).

- *Timing.* The module reports the echo's round trip, so range is `c t / 2` with the speed of sound `c` from the air's
  temperature and humidity (`rl_navigation.sim.ultrasound.speed_of_sound`). A 1 °C error in the assumed temperature is
  about 5.5 mm at 3 m, and the datasheet's own two conversions, 340 m/s and "µs / 58 = cm", disagree by 1.4 %
  (CHANGELOG.md, 2026-11-30).
- *Specular echoes.* A smooth surface returns sound only from the point where its normal faces the sensor. A wall seen
  at an angle echoes from the foot of the perpendicular, so it reads its perpendicular distance, not the distance along
  the axis; past the beam's edge it is silent, and a corner further away may answer instead
  (`rl_navigation.sim.echoes.echoes`; Kuc and Siegel 1987, Leonard and Durrant-Whyte 1992) (CHANGELOG.md, 2026-11-30).
- *A cone that narrows with range.* The echo weakens with distance (spreading, and absorption of about 1.3 dB/m at
  40 kHz) and off the axis (a piston's directivity), and a reading needs it above a threshold, so the angle at which a
  wall still answers shrinks as it gets farther: in the model, about ±29° at 1 m, ±17° at 3 m and ±8° at 4 m
  (CHANGELOG.md, 2026-11-30).
- *A bias in whole cycles.* The receiver fires when the echo's envelope crosses the threshold, on a peak of the 40 kHz
  carrier. A weak echo crosses a few cycles late, and each cycle adds half a wavelength, about 4.3 mm, to the reading,
  at most 7 cycles, about 30 mm, once a calibration removes the first cycle every echo takes
  (`rl_navigation.sim.echoes.ping`) (CHANGELOG.md, 2026-11-30).

![The two-way beam pattern, and the tilts at which a flat wall answers by distance](../../images/sonar_cone.png)

*The cone that narrows with range.* Left, the two-way beam pattern, 6 dB down at 16° and silent at the first null
near 41°. Right, shaded, the tilts at which a flat wall still answers: the main lobe's edge falls from about ±29° at
1 m to ±17° at 3 m and ±8° at 4 m, and closer than about 0.3 m a side lobe past the null answers too (CHANGELOG.md,
2026-12-01).

![A sonar turned through 360 degrees in a room, beside a lidar along its axis](../../images/sonar_sweep.png)

*One sonar turned through 360° in a 4 × 3 m room with a cylinder and a box.* Left, each reading drawn along the
sensor's axis and coloured by what returned it; right, the reading and the lidar range along the same axis. A wall
reads its perpendicular distance over much of the beam, so it is drawn as an arc at one range rather than as the
wall; corners answer from well off the axis, and are drawn outside the room; the cylinder, which covers 16° of axes,
is heard on 36 of them; and 67 of the 360 axes hear nothing (CHANGELOG.md, 2026-12-01).

![Every candidate echo of one ping, by range and strength over the detection threshold](../../images/sonar_echoes.png)

*One ping of that sonar, its axis at 35°, and every candidate echo, labelled with its angle off the axis.* The lidar
along the axis meets the top wall 2.79 m away, but that wall echoes only from the foot of its perpendicular, 1.6 m
away and 55° off the axis, about 20 dB under the threshold. Two echoes cross it: the cylinder's, 16° off the axis, and a
corner's, 3.2 m away. The reading is the earlier one, 1.570 m: the cylinder's 1.553 m plus four half-wavelengths of
detection delay (CHANGELOG.md, 2026-12-01).

Several of the model's constants (the piston's size, the threshold, the corner and edge strengths) are placeholders;
the module docstring of `rl_navigation.sim.ultrasound` lists each with its source.

**A sensor that reads the model.** `rl_navigation.sim.hc_sr04_physical()` is `hc_sr04()` with an echo model
(`RangeSensor.echo_model`): each mount pings the specular echoes from its position along its axis, so an oblique wall
is silent and a corner may answer from farther away. It is opt-in, and a pessimistic sensor for simulation, not a
calibrated one. `RangeSensor.read` draws the same numbers as the cone model, in the same order, so a run's trajectory
is unchanged, but they mean other things: the normal draw is still the timing noise, added to the physical range; the
uniform draw becomes the echo's amplitude jitter, so a reading is lost when its echo falls below the threshold, not by
`dropout_prob`, which is ignored. A low uniform draw is a dropout under the cone and a weak echo here, so the two
modes' losses are coupled. The true ranges `read` returns stay the cone's, the measurement model the estimators assume.

**The module at its pins.** A driver does not call the model; it pulses a trigger line and times an echo line. The
package `rl_hardware` lets that code run, and be tested, with no board attached. `gpio` defines what a
driver is written against: a chip that hands out output and input lines, edge events with a timestamp in one clock
domain, and `read_edges(timeout_ns)`, which returns the batch of edges seen. `fake_gpio` implements it on a virtual
clock that never sleeps, with a bounded edge queue that can overflow and a timestamp model that adds the kernel's or a
userspace program's jitter. `HcSr04Device` listens on the trigger line (a pulse of at least the datasheet's minimum
starts a ping when it falls; a trigger during a ping is ignored), raises the echo line a latency later, holds it for
the round trip `2 r / c` and lowers it, or lowers it at a timeout when nothing answers; a clone that sticks high stays
high until `reset()`. The range comes from a fixed `ScriptedEcho` for a unit test, or from `EchoScene`, which runs
`rl_navigation.sim.echoes.ping` in an arena from the sensor's pose at the moment the trigger falls. The echo latency
and the timeout are placeholders, and so are the timestamp models' jitter values. The dependency runs one way, from
`rl_hardware` to `rl_navigation.sim`, and nothing the simulator, estimators or planner import depends on it
(`rl-hardware` is a distribution of its own, which requires `rl-navigation`).

**The interface and its fake.** Code that uses ranges to navigate (a control loop, a mapper) takes a
`rl_hardware.range_finder.RangeFinder`: `min_range`, `max_range`, `measure()`, which returns a `Reading`,
and `close()`. `range_finder` also holds `Reading`, `Status` and `classify`, the one rule that turns a range into a
reading, so every implementation follows the same contract. `FakeRangeFinder` (`fake_range_finder`) reads a script of
ranges (`None` or `inf` for no echo) through `classify`, so a consumer can be tested with no chip and no simulated
module, and a scripted `Reading` is returned as it is, to test how a consumer handles a fault. Swapping happens at two
levels: a consumer takes any `RangeFinder`, and the driver takes any `GpioChip` and its clock, the fake chip or a
real backend. Both modules use the standard library only. A calibration is not a consumer of this kind: it needs each
ping's echo width and the driver's air and calibration settings, so it logs from the driver itself (see
"Calibrating" below).

**How the driver reads the module.** `rl_hardware.hcsr04.HcSr04` is the driver for one module and a
`RangeFinder`, written against `gpio` only, so the same code runs on the fake chip and on a real backend. It requests
the trigger and echo lines once, holds them across measurements and releases them on `close()` or on leaving a `with`
block. A ping goes as in the diagram: the driver waits out the 60 ms the datasheet asks for between measurements,
checks that the echo line is low (still high is `BUSY`, and `STUCK` after 100 ms, with no trigger sent), drains the
edges queued since the last ping (which clears an overflow they caused), holds the trigger high for 10 µs and lowers
it. It then reads edges, ignoring any stamped before the trigger fell and any fall before this ping's rise, and times
the pulse from rise to fall (CHANGELOG.md, 2026-11-30).

```mermaid
sequenceDiagram
    participant D as HcSr04 (driver)
    participant C as GpioChip
    participant M as HcSr04Device (module)
    D->>C: drain stale edges
    D->>C: trigger high, 10 us, trigger low
    C->>M: trigger falls
    M-->>C: echo rises after the latency
    M-->>C: echo falls after the round trip 2 r / c
    D->>C: read_edges(timeout)
    C-->>D: rise and fall, with timestamps
    D->>D: range = scale * c * width / 2 + offset_m
```

![The trigger and echo lines over four pings on the fake chip's virtual clock](../../images/sonar_timing.png)

*The driver and the simulated module on the fake chip, four pings 60 ms apart at scripted targets of 0.5 m, 1.5 m,
nothing and 3.0 m.* Each echo pulse lasts the round trip `2 r / c` and reads its target to within a micrometre; with
nothing to hear, the module lowers the line at its 38 ms timeout (a placeholder) and the driver reports `NO_ECHO` at
`max_range` (CHANGELOG.md, 2026-12-01).

The range is `scale * c * width / 2 + offset_m`, with `c` from `rl_navigation.sim.ultrasound.speed_of_sound` at the
settings' temperature and humidity, never the datasheet's 340 m/s or "µs / 58"; `scale` and `offset_m` are where a
calibration goes. On the fake chip with the simulated module the driver reads within 1 mm from -10 to 40 °C when it
is told the true temperature; a 1 °C error reads 5.5 mm off at 3 m, and a 10 µs timestamp jitter (a test value, not a
measurement of any kernel) spreads readings by about 2.43 mm (CHANGELOG.md, 2026-11-30). The driver is meant for a
backend that stamps edges in the kernel: stamps made in user space add a delay to each edge, which spreads the width
(a 100 µs mean delay is about 24 mm), and a glitch on the echo line within that delay before the trigger can be read
as the echo.

A ping can fail, and `measure()` says how in `Reading.status` instead of raising: `NO_RESPONSE` (no rise within 50 ms:
no module, or a dead one), `NO_ECHO` (no fall in 50 ms, or a width beyond `max_range`), `TOO_CLOSE`, `BUSY`, `STUCK`
and `OVERFLOW` (the edge queue overflowed during the ping, so the edges read may not be this ping's). The reading
keeps the simulator's contract from the top of this page: `max_range` for every status but `OK` and `TOO_CLOSE`, which
reads `min_range`, so `rl_navigation.sim.sensors.usable_readings` treats driver readings as simulated ones: a range
reads `OK` only strictly between the two limits, so one exactly at `min_range` is `TOO_CLOSE`. The driver judges
deadlines by the edges' timestamps and always reads the edges queued, so a late reader misses nothing; a look at a
`BUSY` or `STUCK` line counts as an attempt for the 60 ms cycle, so a loop polling a stuck line does not spin. With
`median_of = k` (odd) a reading is the median of `k` pings by range, a lost ping counting as `max_range`; a median
lost reports the most serious lost status (`STUCK`, `OVERFLOW`, `NO_RESPONSE`, `BUSY`, then `NO_ECHO`)
(CHANGELOG.md, 2026-11-30).

**Calibrating.** `rl_hardware.calibration` is a desk tool, not imported by the package. `log_pings`
takes one row per ping from an `HcSr04` (raw pings only: it refuses a driver set to take a median, scale or offset),
and `write_log` writes the rows as a CSV: the measured true distance, the target's incidence angle, the air's
temperature and humidity, the echo's width and the status. Then `python -m rl_hardware.calibration --log
pings.csv --report calibration.md` fits the rows at normal incidence, with each range recomputed from its width and air
so the driver's settings do not matter. It fits the dropout (the share of `NO_ECHO`, per distance and pooled, with a
Wilson interval; faults such as `NO_RESPONSE` or `STUCK` are counted apart), the scale and offset of `measured = scale *
d + offset` by least squares, and the noise as the fit's residual spread and the spread at each distance, each with a
confidence interval and its reading count, and says whether the noise varies with distance. A log at one distance is
refused (the command stops with a message), since it cannot tell scale from offset. The report suggests
`HcSr04Settings.scale = 1 / scale`, `offset_m = -offset / scale`, and `hc_sr04()`'s `noise_std` and `dropout_prob`. They
are suggestions: the tool edits nothing, and a real sensor's values come from a real log (a test recovers the true
values within their intervals on the fake chip with the simulated module, which says the method works, not what a sensor
does).

![Calibrating a simulated sensor with a known error](../../images/sonar_calibration.png)

*A calibration of a simulated sensor with a known error*: scale 1.03, offset 12 mm, noise 4 mm and 5 % dropout,
illustrative values rather than a real sensor's. Forty pings at each of eight distances are logged through the driver
and fitted: left, the pings and the fitted line; middle, the residuals; right, the dropout at each distance with its
Wilson interval. The fit gives scale 1.0303 [1.0299, 1.0307], offset 11.6 mm [10.7, 12.4], noise 3.92 mm [3.64, 4.26]
and dropout 4.1 % [2.4, 6.8], each with its 95 % interval (CHANGELOG.md, 2026-12-01).

```python
import numpy as np

from rl_navigation.sim import LayoutParams, World, generate_layout, hc_sr04

rng = np.random.default_rng(0)
# an arena, a start pose and a goal, with a path between them guaranteed
layout = generate_layout(rng, LayoutParams())
sensor = hc_sr04()
world = World(layout.arena, sensor, layout.start, layout.goal)
readings, _ = world.read_sensors(rng)  # 5 ranges in metres; max_range where there is no echo
motion = world.step(0.2, 0.0, rng)  # drive straight at 0.2 m/s for one step
```

## Odometry

A differential-drive robot counts the turns of each wheel. `rl_navigation.sim.WheelOdometry` models the encoders: a
reading is a `(2,)` array, the left and the right wheel's travel in metres since the previous reading, forward positive,
and each wheel's travel carries independent Gaussian noise whose variance grows with the distance it rolled, `k ×
|travel|` (Siegwart, Nourbakhsh and Scaramuzza, *Introduction to Autonomous Mobile Robots*, section 5.2.4). The wheel
base is 0.2 m and `k` is 2.5e-4 m; both are placeholders until the encoders are calibrated on the robot (the
maintainer's decision) (CHANGELOG.md, 2026-11-06). The same object is the motion model of the state estimators: the
noise they assume is the noise the simulator draws. Chaining the readings into a pose is *dead reckoning*, and its error
only grows, which the [estimation](estimation.md) and [mapping](mapping.md) pages measure.

Continue with [Estimation](estimation.md). The Gymnasium environments built on this simulator, with their actions,
observation and reward, are on [the challenge page](../challenges/navigation.md); how to install the libraries on a
robot is in [docs/navigation.md](../../navigation.md#installing-on-the-robot).
