"""The virtual robot: a MuJoCo two-wheeled base whose motor board, LEDs and HC-SR04 sonars are emulated
behind the interfaces the drivers use on the robot, so the drivers run against it unchanged.

**The clock is the master.** One :class:`~rl_hardware.fake_gpio.VirtualClock` is the time of
everything: the physics step, the drive's tick and any other repeating action (:meth:`VirtualRobot.every`)
are self-rescheduling actions on it. A driver's blocking call (``HcSr04.measure``, ``Led.play``) waits on
the same clock and so advances the world and the drive with it, as on the robot, where the drive ticks on
its own thread during a ping. Two rules follow:

- never call a driver from inside a scheduled action: the clock's ``run_until`` is not re-entrant;
- an exception in a scheduled action surfaces from the call that was waiting on the clock;
  :meth:`VirtualRobot.advance` then closes the robot and re-raises.

Everything runs on one thread: the clock, the fake chip and the fake board are not thread-safe.

**A reset.** The viewer's Simulation -> Reset (``mj_resetData``, applied inside the viewer's
``sync``, on the clock's thread) and :meth:`VirtualRobot.reset_to_start` put the robot back at its
start pose. The next physics step
notices it (the physics' time went back) and calls :attr:`VirtualRobot.on_reset`, which the command
line posts to the run as :class:`~rl_hardware.runtime.events.AtStart`.
"""

from __future__ import annotations

import dataclasses
import math
import warnings
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

from rl_hardware.drive import DifferentialDrive, DriveParams
from rl_hardware.fake_gpio import FakeChip, VirtualClock
from rl_hardware.fake_motors import FakeMotorBoard
from rl_hardware.hcsr04_device import EchoScene, HcSr04Device
from rl_hardware.virtual.world import (
    LED_PREFIX,
    MOTORS,
    SONAR_PREFIX,
    WHEELS,
    RobotGeometry,
    build_world,
    led_colours,
    planar_pose,
    robot_geometry,
    timestep_ns,
)
from rl_hardware.wheel_model import MotorModel, WheelTruth
from rl_navigation.sim.geometry import Arena
from rl_navigation.sim.odometry import WheelOdometry
from rl_navigation.sim.ultrasound import HC_SR04_MODEL, TransducerModel

if TYPE_CHECKING:
    import mujoco

    from rl_hardware.virtual.person import WalkingPerson

LEFT_CHANNEL = 0
RIGHT_CHANNEL = 1
DEFAULT_PARAMS = DriveParams(
    max_wheel_speed=0.5,
    max_accel=1.0,
    watchdog_ns=500_000_000,
    period_ns=20_000_000,
    odometry=WheelOdometry(wheel_base=0.2),
)


def default_params(geometry: RobotGeometry) -> DriveParams:
    """:data:`DEFAULT_PARAMS` with ``geometry``'s wheel base: the drive's settings of a robot model
    driven without settings of its own."""
    return dataclasses.replace(
        DEFAULT_PARAMS, odometry=WheelOdometry(wheel_base=geometry.wheel_base)
    )


def believed_wheels(params: DriveParams) -> tuple[WheelTruth, WheelTruth]:
    """The ``(left, right)`` wheels that ``params`` describe: each side's dead zone, the top speed its
    gain trims down to the drive's, and its wiring.

    They undo the duties :class:`~rl_hardware.drive.DifferentialDrive` writes: an inverted side's duty
    is negative for a forward speed, as on the robot, and its wheel is wired the other way, so the
    robot drives as commanded.
    """

    def wheel(dead_zone: float, gain: float, inverted: bool) -> WheelTruth:
        motor = MotorModel(params.max_wheel_speed / gain, dead_zone)
        return WheelTruth(motor, motor, inverted)

    left_zone, right_zone = params.dead_zones
    return (
        wheel(left_zone, params.left_gain, params.left_inverted),
        wheel(right_zone, params.right_gain, params.right_inverted),
    )


class VirtualRobot:
    """A two-wheeled base in an arena, on a virtual clock, with its hardware emulated.

    Robot code gets the hardware as it would on the robot: :attr:`board` (motor channels
    :data:`LEFT_CHANNEL` and :data:`RIGHT_CHANNEL`), :attr:`chip` (each sonar's trigger and echo
    offsets in :attr:`sonar_pins`, each LED's offset in :attr:`led_pins`) and :attr:`clock`. The
    :attr:`drive` is built here because the clock ticks it (it never runs its own thread).
    :meth:`true_pose`, :meth:`wheel_angles` and :meth:`wheel_rim_speeds` are the simulator's ground
    truth, for tests, encoders and the motors' noise.

    Args:
        arena: The room, in whose frame the world is built (see
            :func:`~rl_hardware.virtual.world.build_world`).
        start: The start pose ``(x, y, theta)``.
        params: The drive's settings; None for :data:`DEFAULT_PARAMS` with the model's own wheel
            base. A wheel base that differs from the model's is reported with a warning, not
            refused: it is how a calibration error is emulated.
        wheels: The ``(left, right)`` wheels' truth; None for :func:`believed_wheels`, the wheels the
            drive's settings describe. Give others to emulate a calibration error or a motor wired
            against its settings.
        robot_xml: A robot MJCF file that follows the contract of
            :mod:`rl_hardware.virtual.world`; None for the packaged base.
        seed: Seeds the sonars' amplitude jitter, one stream each, spawned from it, and then the
            streams :meth:`spawn_rng` hands out.
        echo_model: The sonars' transducer and air.
        clock: The clock of everything, at time 0 (a
            :class:`~rl_hardware.fake_gpio.PacedClock` keeps the world to the wall clock); None for a
            new :class:`~rl_hardware.fake_gpio.VirtualClock`.
        person: A simulated person in the room (``--follow``), as MuJoCo's body ``person``, put
            where the person is on the clock before every physics step (so a viewer's Reset moves
            it back for one step at most); None for none. It touches nothing.

    Raises:
        RobotModelError: The robot model breaks the contract.
        ValueError: A wheel has a ``breakaway_margin``, which is not simulated here; a clock that
            is not at time 0.
    """

    def __init__(
        self,
        arena: Arena,
        start: ArrayLike,
        *,
        params: DriveParams | None = None,
        wheels: tuple[WheelTruth, WheelTruth] | None = None,
        robot_xml: str | Path | None = None,
        seed: int | np.random.SeedSequence = 0,
        echo_model: TransducerModel = HC_SR04_MODEL,
        clock: VirtualClock | None = None,
        person: WalkingPerson | None = None,
    ) -> None:
        if wheels is not None and any(wheel.breakaway_margin for wheel in wheels):
            raise ValueError("The virtual robot does not simulate a wheel's breakaway_margin.")
        if clock is not None and clock.now_ns() != 0:
            raise ValueError(f"The virtual robot's clock must start at 0, got {clock.now_ns()} ns.")
        import mujoco

        self.arena = arena
        self.person = person
        person_at = None if person is None else person.position(0)
        self.model: mujoco.MjModel = build_world(arena, robot_xml, person_at=person_at)
        self.data: mujoco.MjData = mujoco.MjData(self.model)
        self.geometry: RobotGeometry = robot_geometry(self.model)
        if params is None:
            params = default_params(self.geometry)
        self.params = params
        self.wheels = believed_wheels(params) if wheels is None else wheels
        self._warn_on_mismatch()
        self._timestep_ns = timestep_ns(self.model)
        self._steps = 0
        self._closed = False
        model = self.model
        self._base_qpos = int(model.jnt_qposadr[model.body("base").jntadr[0]])
        self._wheel_qpos = [int(model.joint(name).qposadr[0]) for name in WHEELS]
        self._wheel_dof = [int(model.joint(name).dofadr[0]) for name in WHEELS]
        self._motors = [int(model.actuator(name).id) for name in MOTORS]
        self._on_robot = model.body_rootid[model.geom_bodyid] == model.body("base").id
        self._floor = int(model.geom("floor").id)
        self._person_mocap = (
            None if person is None else int(model.body_mocapid[model.body("person").id])
        )
        # +1 where the joint's angle grows as the wheel rolls forward: sign(axis . y), from the scale.
        self._wheel_forward = [
            float(np.sign(scale * model.actuator_gear[motor][0]))
            for scale, motor in zip(self.geometry.wheel_scale, self._motors, strict=True)
        ]
        self._place(np.asarray(start, dtype=float))
        self._wheels_stepped = self.data.qpos[self._wheel_qpos].copy()
        self._time_stepped = float(self.data.time)  # the physics' time the last step left
        #: Called, on the clock's thread, at the physics step after a reset (see the module
        #: docstring); None for nothing. It must not wait on the clock.
        self.on_reset: Callable[[], None] | None = None

        self.clock = VirtualClock() if clock is None else clock
        self.chip = FakeChip(self.clock)
        self.board = FakeMotorBoard(self.clock)
        self.sonar_pins: dict[str, tuple[int, int]] = {}
        self.led_pins: dict[str, int] = {}
        self._sites: dict[str, int] = {}
        self._wire_sonars(seed, echo_model)
        self._wire_leds()
        self.drive = DifferentialDrive.on_board(
            self.board, LEFT_CHANNEL, RIGHT_CHANNEL, self.clock, params, consumer="virtual-robot"
        )
        self.every(self._timestep_ns, self._step_physics)
        self.every(params.period_ns, self.drive.tick)

    # --- Building ------------------------------------------------------------------------------

    def _warn_on_mismatch(self) -> None:
        believed = self.params.odometry.wheel_base
        built = self.geometry.wheel_base
        if not math.isclose(believed, built, rel_tol=1e-6):
            warnings.warn(
                f"The drive's wheel base, {believed} m, differs from the model's, {built} m: the robot "
                "will turn at a different rate than commanded.",
                UserWarning,
                stacklevel=3,
            )

    def _place(self, start: NDArray[np.float64]) -> None:
        import mujoco

        x, y, theta = (float(value) for value in start)
        qpos = self.data.qpos
        i = self._base_qpos
        qpos[i : i + 2] = (x, y)
        qpos[i + 3 : i + 7] = (math.cos(theta / 2), 0.0, 0.0, math.sin(theta / 2))
        # The viewer's Simulation -> Reset (mj_resetData) restores qpos0, where the model's base sits
        # at the arena's corner: make the start pose the model's own, so a reset returns there. Each
        # robot compiles its own model, so no other robot shares this.
        self.model.qpos0[i : i + 7] = qpos[i : i + 7]
        mujoco.mj_forward(self.model, self.data)

    def _wire_sonars(self, seed: int | np.random.SeedSequence, echo_model: TransducerModel) -> None:
        import mujoco

        names = [
            self.model.site(i).name
            for i in range(self.model.nsite)
            if self.model.site(i).name.startswith(SONAR_PREFIX)
        ]
        root = seed if isinstance(seed, np.random.SeedSequence) else np.random.SeedSequence(seed)
        self._seed_sequence = root
        streams = root.spawn(len(names))
        for name, stream in zip(names, streams, strict=True):
            sonar = name.removeprefix(SONAR_PREFIX)
            trigger = 2 * len(self.sonar_pins)
            self.sonar_pins[sonar] = (trigger, trigger + 1)
            self._sites[sonar] = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, name)
            scene = EchoScene(
                self.arena,
                partial(self._sonar_pose_at, sonar),
                echo_model,
                np.random.default_rng(stream),
            )
            HcSr04Device(self.chip, trigger, trigger + 1, scene)

    def spawn_rng(self) -> np.random.Generator:
        """A new random stream from the robot's seed, for a device added after it was built (the
        virtual microphone's noise, say). The sonars' streams were spawned first, so they are the
        same whether or not this is called; each call gives the next stream."""
        return np.random.default_rng(self._seed_sequence.spawn(1)[0])

    def _wire_leds(self) -> None:
        offset = 2 * len(self.sonar_pins)
        for i in range(self.model.ngeom):
            name = self.model.geom(i).name
            if not name.startswith(LED_PREFIX):
                continue
            material = self.model.geom_matid[i]
            lit, dark = led_colours(
                self.model.geom_rgba[i], self.model.mat_rgba[material] if material >= 0 else None
            )
            self.led_pins[name.removeprefix(LED_PREFIX)] = offset
            self.model.geom_rgba[i] = dark
            self.chip.listen(offset, partial(self._show_led, i, lit, dark))
            offset += 1

    def _show_led(
        self, geom: int, lit: NDArray[np.float64], dark: NDArray[np.float64], value: bool, _: int
    ) -> None:
        self.model.geom_rgba[geom] = lit if value else dark

    # --- Time ----------------------------------------------------------------------------------

    @property
    def closed(self) -> bool:
        """Whether :meth:`close` has run (or an error in a scheduled action closed the robot)."""
        return self._closed

    @property
    def physics_time_ns(self) -> int:
        """The physics' time: whole steps, at most one step behind the clock."""
        return self._steps * self._timestep_ns

    def every(self, period_ns: int, action: Callable[[], None]) -> None:
        """Run ``action`` every ``period_ns`` from now on the clock, until :meth:`close`.

        The action must not call a driver or wait on the clock (see the module's rules).

        Raises:
            ValueError: ``period_ns`` is not positive.
        """
        if period_ns <= 0:
            raise ValueError(f"A repeating action's period must be positive, got {period_ns} ns.")

        def run() -> None:
            if self._closed:
                return
            action()
            self.clock.schedule(self.clock.now_ns() + period_ns, run)

        self.clock.schedule(self.clock.now_ns() + period_ns, run)

    def advance(self, duration_ns: int) -> None:
        """Advance the world by ``duration_ns`` of virtual time.

        Raises:
            RuntimeError: The robot is closed.
            ValueError: ``duration_ns`` is negative.
            Exception: What a scheduled action raised; the robot is closed first.
        """
        if self._closed:
            raise RuntimeError("The virtual robot is closed.")
        if duration_ns < 0:
            raise ValueError(f"Cannot advance by a negative duration, {duration_ns} ns.")
        try:
            self.clock.sleep_ns(duration_ns)
        except BaseException:
            self.close()
            raise

    def _keep_wheel_angles(self) -> None:
        """Put back the wheel angles the last physics step left, if the viewer changed them: its Reset
        zeroes them, and the steps it takes itself on a paused simulation (Left, Right) are not
        counted either. A reset moves the robot, not its encoders' count, which must not read it as a
        backward roll. Their angles touch no contact or sensor, so no ``mj_forward`` is needed."""
        wheels = self._wheel_qpos
        if not np.array_equal(self.data.qpos[wheels], self._wheels_stepped):
            self.data.qpos[wheels] = self._wheels_stepped

    def reset_to_start(self) -> None:
        """Put the robot back at its start pose, as the viewer's Reset does (``mj_resetData``); the
        wheels' count carries on, and :attr:`on_reset` is called at the next physics step."""
        import mujoco

        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)

    def _step_physics(self) -> None:
        import mujoco

        # Assumed: only a reset puts the time back, and it puts the robot at its start pose
        # (MuJoCo's qpos0), as the viewer's Reset and reset_to_start do; on_reset's listeners rely on
        # it. Another way to rewind the time (a viewer feature) would be taken for a reset.
        reset = self.data.time < self._time_stepped
        self._keep_wheel_angles()
        radius = self.geometry.wheel_radius
        for wheel, channel, actuator, scale in zip(
            self.wheels,
            (LEFT_CHANNEL, RIGHT_CHANNEL),
            self._motors,
            self.geometry.wheel_scale,
            strict=True,
        ):
            # Without a breakaway a wheel's speed does not depend on whether it was turning
            speed, _ = wheel.speed(self.board.duty(channel), turning=False)
            self.data.ctrl[actuator] = scale * speed / radius  # RobotGeometry's rule
        if self.person is not None:
            self.data.mocap_pos[self._person_mocap, :2] = self.person.position(self.clock.now_ns())
        mujoco.mj_step(self.model, self.data)
        self._steps += 1
        self._wheels_stepped = self.data.qpos[self._wheel_qpos].copy()
        self._time_stepped = float(self.data.time)
        if reset and self.on_reset is not None:
            self.on_reset()

    # --- Ground truth --------------------------------------------------------------------------

    def true_pose(self) -> NDArray[np.float64]:
        """The base's pose ``(x, y, theta)`` in the arena's frame, from the physics."""
        i = self._base_qpos
        w, qx, qy, qz = self.data.qpos[i + 3 : i + 7]
        theta = math.atan2(2.0 * (w * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        return np.array([self.data.qpos[i], self.data.qpos[i + 1], theta])

    def room_contacts(self) -> list[tuple[str, str]]:
        """``(robot geom, room geom)`` the names of each pair in contact now, the floor left out: a
        robot touching nothing but the floor gives ``[]``."""
        model, data = self.model, self.data
        touches = []
        for k in range(data.ncon):
            first, second = (int(g) for g in data.contact[k].geom)
            if self._floor in (first, second) or self._on_robot[first] == self._on_robot[second]:
                continue
            mine, room = (first, second) if self._on_robot[first] else (second, first)
            touches.append((model.geom(mine).name, model.geom(room).name))
        return touches

    def wheel_angles(self) -> NDArray[np.float64]:
        """The ``(left, right)`` wheel angles in radians, forward positive, since the start: they carry
        on across the viewer's Reset, which puts the robot back at its start. They are the angles
        the last physics step left, so a read changes nothing."""
        return np.array(self._wheel_forward) * self._wheels_stepped

    def wheel_rim_speeds(self) -> NDArray[np.float64]:
        """The ``(left, right)`` wheels' rim speeds in m/s, forward positive, from the physics."""
        radius = self.geometry.wheel_radius
        return np.array(
            [
                sign * self.data.qvel[i] * radius
                for sign, i in zip(self._wheel_forward, self._wheel_dof, strict=True)
            ]
        )

    def sonar_pose(self, name: str) -> tuple[NDArray[np.float64], float]:
        """Sonar ``name``'s ``(origin, axis)`` in the arena's plane now: ``(2,)`` metres and the
        direction it points in radians."""
        site = self._sites[name]
        return planar_pose(self.data.site_xpos[site], self.data.site_xmat[site])

    def _sonar_pose_at(self, name: str, _time_ns: int) -> tuple[NDArray[np.float64], float]:
        # Called at the trigger's time, on the clock: the physics has stepped up to it, and the site's
        # pose is from the last step's start (MuJoCo's kinematics precede integration): at most two
        # steps old, about 2 mm at 0.5 m/s.
        return self.sonar_pose(name)

    # --- Closing -------------------------------------------------------------------------------

    def close(self) -> None:
        """Stop every repeating action, stop the drive (zeros, channels released), close the board
        and the chip. Closing twice is a no-op."""
        if self._closed:
            return
        self._closed = True
        try:
            self.drive.close()
        finally:
            self.board.close()
            self.chip.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
