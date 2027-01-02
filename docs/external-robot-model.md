# Driving Your Robot's Model in the Virtual Robot

A downstream project, in its own repository with the `rl-navigation` and `rl-hardware[virtual]` wheels installed,
can run the real drivers against its own robot's MuJoCo model, without any edit here: the same emulated motor board,
LEDs and HC-SR04 sonars, on the same virtual clock as the packaged two-wheeled base (docs/usage.md,
[The virtual robot](usage.md#the-virtual-robot)). This page writes a minimal model, says how to export one from CAD,
checks it with `--check-model`, drives it, and then runs a robot's own step and parts on it. The model and the commands
below were run as written on 2026-12-11, and section 6's example on 2027-01-01 (`tests/test_virtual_launch.py` runs it
from this page).

## 1. What the model must contain

The rules live in one place, the docstring of `rl_hardware.virtual.world`, which ships in the wheel:

```bash
python -c "import rl_hardware.virtual.world as w; help(w)"
```

In short: a free body `base`, two hinge wheels `left_wheel` and `right_wheel` on one axle with velocity motors
`left_motor` and `right_motor`, and any number of `sonar_<name>` sites and `led_<name>` geoms. The docstring has
the exact names, shapes and tolerances; `--check-model` (section 4) tells you which of them a model breaks.

The frames, seen from above, with the base's origin where the docstring puts it:

```text
                 base x (forward)
                      ^
                      |        sonar_front: a site whose own x axis
             +--------|----+   is the direction the sonar points
   left_wheel|  [] ---+--> |   ---->
     (+y)    |  ||    |    |
   y <-------|--||----o    |   o  the base's origin; z points up, out of the page
             |  ||         |
  right_wheel|  []         |   || the axle: both wheel joints turn about it,
     (-y)    +-------------+      parallel to the base's y axis, left wheel at +y
```

Forward is the base's x axis, left its y axis, up its z axis. Which way each wheel's joint axis and motor gear
point does not matter: forward is read from them. The sonars are 2D: each hears the navigation room in the plane
from its site's planar position and heading.

## 2. A minimal model

```xml
<mujoco model="my robot">
  <option timestep="0.002" integrator="implicitfast"/>
  <worldbody>
    <body name="base" pos="0 0 0.04">
      <freejoint name="base"/>
      <geom name="chassis" type="box" size="0.09 0.06 0.02" pos="0 0 0.02" mass="0.8"/>
      <geom name="caster" type="sphere" size="0.01" pos="0.07 0 -0.03" condim="1" priority="1"
            mass="0.01"/>
      <geom name="tail" type="sphere" size="0.01" pos="-0.07 0 -0.03" condim="1" priority="1"
            mass="0.01"/>
      <site name="sonar_front" pos="0.09 0 0.02" size="0.01"/>
      <geom name="led_status" type="sphere" size="0.008" pos="0 0 0.045" rgba="0 1 0 1"
            contype="0" conaffinity="0" mass="0.001"/>
      <body name="left_wheel" pos="0 0.075 0">
        <joint name="left_wheel" type="hinge" axis="0 1 0" armature="0.0005"/>
        <geom name="left_wheel" type="cylinder" size="0.04 0.01" zaxis="0 1 0" mass="0.05"/>
      </body>
      <body name="right_wheel" pos="0 -0.075 0">
        <joint name="right_wheel" type="hinge" axis="0 1 0" armature="0.0005"/>
        <geom name="right_wheel" type="cylinder" size="0.04 0.01" zaxis="0 1 0" mass="0.05"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <velocity name="left_motor" joint="left_wheel" kv="0.5" forcelimited="true" forcerange="-0.2 0.2"/>
    <velocity name="right_motor" joint="right_wheel" kv="0.5" forcelimited="true" forcerange="-0.2 0.2"/>
  </actuator>
</mujoco>
```

Save it as `my_robot.xml`. The base sits at the wheels' radius above the floor, the two casters (condim 1 and
priority 1, so they slide) hold it level, and the LED collides with nothing. The model holds the robot only: the
virtual robot adds the floor and the room's walls and obstacles.

Keep the wheel joints' `armature`: it is the inertia of the motor and gears as the wheel feels it. Without it, in
each step the floor's push moves the robot while the light wheel hardly responds, so the robot runs ahead of its wheels
while the drive ramps or reverses, and the wheel angles no longer tell how far it went. What counts is the inertia
beside `timestep * kv * gear^2`: here the armature is half of that (0.002 x 0.5 x 1 / 2), which keeps the slip under
1 mm in 0.1 s. Raise it in step if you raise one of the three; there is no need to lower it. `--check-model` prints a
note when a wheel joint has none.

A model exported the way a CAD tool writes one, with a mesh shell, nested bodies, angles in radians, reversed
wheel axes and gears other than 1, is the test model
[tests/data/virtual_robot/robot.xml](../tests/data/virtual_robot/robot.xml).

## 3. Exporting from CAD

- **Format**: MJCF only. MuJoCo loads a URDF and can save it as MJCF (`model = mujoco.MjModel.from_xml_path(
  "robot.urdf")`, then `mujoco.mj_saveLastXML("robot.xml", model)`); rename and add what the contract asks after.
- **Units**: metres and kilograms. Many CAD tools export meshes in millimetres: scale them in the `<mesh>` element
  (`scale="0.001 0.001 0.001"`) rather than editing the files.
- **Meshes**: OBJ or STL beside the model, found relative to the model file through `<compiler meshdir="meshes"/>`
  (MuJoCo's rule), so the folder can be moved or copied as a whole. Use a mesh for the look, as a visual geom
  (`contype="0" conaffinity="0"` and an explicit `mass`), and keep the wheels' own geoms cylinders or spheres: their
  radius is the wheel's.
- **Frames**: the root body `base` has x forward, y left and z up. Its origin can be anywhere on the robot (the
  test model's is behind its chassis' centre); between the wheels on the axle is the simplest. A CAD export with y
  up or z forward is turned once, by an `euler` or `quat` on a body inside `base` that holds the exported parts, not
  by moving each part.
- **Names**: rename the exported bodies, joints, geoms and actuators to the contract's names; anything else may keep
  its CAD name, except that no geom may take the arena's names (`floor`, and names starting `boundary_`, `circle_`,
  `box_` or `wall_`), and no geom or body the simulated person's (`person`, and names starting `person_`).

## 4. Checking the model

```bash
python -m rl_hardware.virtual --check-model --robot-xml my_robot.xml
```

```text
robot model: my_robot.xml
wheel radius 0.0400 m, wheel base 0.1500 m, wheel scale left +1, right +1
footprint radius 0.1162 m
sonars (fake chip offsets; mount in the base's frame):
  front: trigger 0, echo 1, at (0.090, 0.000) m facing 0.0 degrees
LEDs (fake chip offsets):
  status: pin 2
the model follows the contract.
```

It opens no window and runs nothing. The wheel scale is each wheel's control per unit of forward speed
(`RobotGeometry`), the footprint radius how far the robot reaches from the base's origin in the plane (the rooms
keep that much clear around the start), and the offsets are the fake chip's lines your sonar and LED drivers use. A
model that breaks the contract, does not load, or is too big for the 5 x 5 m room (a model in millimetres, say),
prints every problem it has and exits with 3 (2 is a mistake in the command's own arguments):

```text
the robot model was refused:
The robot model has no geom named "right_wheel".
The robot model has no actuator named "left_motor".
```

## 5. Driving it

```bash
python -m rl_hardware.virtual --robot-xml my_robot.xml --headless --seconds 2   # no window; prints the sonar
python -m rl_hardware.virtual --robot-xml my_robot.xml --seed 1                 # MuJoCo's viewer; needs a display
python -m rl_hardware.virtual --robot-xml my_robot.xml --record my_robot.mp4 --seconds 3
```

The room is drawn by the seed as for the packaged base, with its start kept clear by the model's footprint. Add
`--drive-config my_robot.toml` to drive with the settings file your robot uses (its format and what it changes:
[The virtual robot](usage.md#the-virtual-robot)); a wheel base in it that differs from the model's is reported with a
warning. In code, give the model's path to `VirtualRobot`; without `params` its drive takes the model's wheel base:

```python
import numpy as np

from rl_hardware.hcsr04 import HcSr04, HcSr04Settings
from rl_hardware.virtual import VirtualRobot
from rl_navigation.sim.geometry import Arena

with VirtualRobot(Arena(3.0, 3.0), np.array([1.0, 1.5, 0.0]), robot_xml="my_robot.xml") as robot:
    trigger, echo = robot.sonar_pins["front"]
    with HcSr04(robot.chip, robot.clock, HcSr04Settings(trigger, echo)) as sonar:
        for _ in range(10):  # 1 s at 0.2 m/s, the watchdog fed every 0.1 s
            robot.drive.command(0.2, 0.0)
            robot.advance(100_000_000)
        print(robot.true_pose(), sonar.measure())
```

A model inside your own Python package is given as a real path, so MuJoCo finds its meshes:
`with importlib.resources.as_file(files("my_robot") / "robot.xml") as path: VirtualRobot(..., robot_xml=path)`.

## 6. Running your robot's own step

The commands above drive your model with the command line's own modes. A robot with a step of its own, and parts the
virtual robot does not have, runs them with `launch_robot` (`rl_hardware.virtual.launch`), which opens the same viewer,
plays the same key scripts and records the same way. Give it a function that puts your robot together from the virtual
robot's hardware and the room: your step, a bundle with your extra parts, and how to tell that your robot has finished.

This robot has a head that pans. Add the head to `my_robot.xml`, inside the body `base`, and its motor to `<actuator>`:

```xml
<body name="head" pos="0 0 0.06">
  <joint name="pan" type="hinge" axis="0 0 1" damping="0.01"/>
  <geom name="head" type="box" size="0.02 0.03 0.015" mass="0.02" contype="0" conaffinity="0"/>
</body>
```

```xml
<position name="pan" joint="pan" kp="0.05"/>
```

Save this beside it as `my_robot.py`. The robot drives ahead for 2 s while its head looks from side to side, and the
arrows can take the drive from it, because its own arbiter holds the keys as one of its sources:

```python
import math
import sys
from dataclasses import replace

from rl_hardware.drive import DriveParams
from rl_hardware.led import Pattern
from rl_hardware.runtime import ArbiterStep, Outputs, Priority
from rl_hardware.virtual.key_script import parse_key_script
from rl_hardware.virtual.keys import KeySource, KeyTarget
from rl_hardware.virtual.launch import Assembly, Show, launch_robot
from rl_navigation.sim.odometry import WheelOdometry

DRIVE = DriveParams(
    max_wheel_speed=0.5,
    max_accel=1.0,
    watchdog_ns=500_000_000,
    period_ns=20_000_000,
    odometry=WheelOdometry(wheel_base=0.15),
)
AHEAD_NS = 2_000_000_000


class PanHead:
    """The head's motor in the simulation; on the robot, a driver with the same method."""

    def __init__(self, robot):
        self._motor = robot.data.actuator("pan")

    def command(self, angle):
        self._motor.ctrl[0] = angle


class Ahead:
    """Drives ahead for 2 s from its first tick: on the robot, a run's clock does not start at 0."""

    def __init__(self):
        self._start_ns = None
        self.elapsed_ns = 0

    def step(self, now_ns, sensors):
        if self._start_ns is None:
            self._start_ns = now_ns
        self.elapsed_ns = now_ns - self._start_ns
        return Outputs(command=(0.2, 0.0)) if self.elapsed_ns < AHEAD_NS else Outputs()


class MyRobot:
    """The robot's step: the keys and its own driving behind one arbiter, its head looking around."""

    def __init__(self):
        self.ahead = Ahead()
        keys = KeySource(KeyTarget(), Pattern.blink(5.0, repeat=2), "status")
        self._arbiter = ArbiterStep(
            {"keys": (Priority.USER, keys), "ahead": (Priority.AUTONOMY, self.ahead)}
        )

    def step(self, now_ns, sensors):
        outputs = self._arbiter.step(now_ns, sensors)
        look = 0.8 * math.sin(self.ahead.elapsed_ns / 1e9 * math.pi)
        return replace(outputs, actuators={"pan": look})


def assemble(hardware, layout):
    step = MyRobot()

    def ended():
        return step.ahead.elapsed_ns >= AHEAD_NS and hardware.bundle.drive.speeds == (0.0, 0.0)

    bundle = replace(hardware.bundle, actuators={"pan": PanHead(hardware.robot)})
    return Assembly(bundle, step, ended)


show = Show(headless=True) if "--headless" in sys.argv else None  # None: MuJoCo's viewer
keys = parse_key_script("1 blink") if show is None else []
status = launch_robot(assemble, DRIVE, seed=1, robot_xml="my_robot.xml", show=show, keys=keys)
print("exit status", status)
sys.exit(status)
```

`python my_robot.py --headless` runs it until `ended()` says so, in a second or so, and `python my_robot.py` in the
viewer until you close it. `Show(seconds=3, record=Path("my_robot.mp4"))` records it. What to know:

- **The launcher puts no arbiter around your step.** Key codes, Insert (`ExploreAgain`) and the viewer's Reset
  (`AtStart`) arrive in `Sensors.events`; without a `KeySource` in your step, the keys do nothing.
- **`ended` ends a run without a window**, and not before the tick after a key script's last event. The viewer stays
  open on the stopped robot. A headless run without `ended` needs `seconds`, and so does one with keys.
- **`DRIVE` has no default**: give the settings your robot uses, or the simulation ramps as no robot of yours does.
- **The same step runs on the robot**: `run_robot(MyRobot(), bundle)` with a bundle of your real drivers
  (its clock is the machine's, so a step counts from its first tick;
  [the robot runtime](usage.md#the-robot-runtime-one-step-on-the-virtual-robot-and-the-robot)).
  Only `assemble` and `PanHead` are the simulation's.
