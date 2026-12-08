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
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable
from dataclasses import dataclass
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
    SONAR_PREFIX,
    RobotGeometry,
    build_world,
    robot_geometry,
    timestep_ns,
)
from rl_navigation.sim.geometry import Arena
from rl_navigation.sim.odometry import WheelOdometry
from rl_navigation.sim.ultrasound import HC_SR04_MODEL, TransducerModel

if TYPE_CHECKING:
    import mujoco

LEFT_CHANNEL = 0
RIGHT_CHANNEL = 1
LED_DIM = 0.2  # a dark LED's colour is its lit colour times this (alpha kept)
DEFAULT_PARAMS = DriveParams(
    max_wheel_speed=0.5,
    max_accel=1.0,
    watchdog_ns=500_000_000,
    period_ns=20_000_000,
    odometry=WheelOdometry(wheel_base=0.2),
)


@dataclass(frozen=True)
class MotorModel:
    """The motors' truth: the wheel speed a duty gives, which may differ from what
    :class:`~rl_hardware.drive.DriveParams` believes (a calibration error to emulate).

    Args:
        max_wheel_speed: Wheel rim speed at full duty in m/s (> 0, finite).
        dead_zone: Duty size below which the wheel does not turn, in ``[0, 1)``.

    Raises:
        ValueError: A speed that is not positive and finite, or a dead zone outside ``[0, 1)``.
    """

    max_wheel_speed: float
    dead_zone: float = 0.0

    def __post_init__(self) -> None:
        if not (math.isfinite(self.max_wheel_speed) and self.max_wheel_speed > 0.0):
            raise ValueError(
                f"MotorModel max_wheel_speed must be positive and finite, got {self.max_wheel_speed}."
            )
        if not 0.0 <= self.dead_zone < 1.0:
            raise ValueError(f"MotorModel dead_zone must be in [0, 1), got {self.dead_zone}.")

    def speed(self, duty: float) -> float:
        """The wheel rim speed in m/s for ``duty`` in [-1, 1]: 0 inside the dead zone, then linear
        up to ``max_wheel_speed`` at full duty."""
        size = min(abs(duty), 1.0)
        if size <= self.dead_zone:
            return 0.0
        rim = (size - self.dead_zone) / (1.0 - self.dead_zone) * self.max_wheel_speed
        return math.copysign(rim, duty)


class VirtualRobot:
    """A two-wheeled base in an arena, on a virtual clock, with its hardware emulated.

    Robot code gets the hardware as it would on the robot: :attr:`board` (motor channels
    :data:`LEFT_CHANNEL` and :data:`RIGHT_CHANNEL`), :attr:`chip` (each sonar's trigger and echo
    offsets in :attr:`sonar_pins`, each LED's offset in :attr:`led_pins`) and :attr:`clock`. The
    :attr:`drive` is built here because the clock ticks it (it never runs its own thread).
    :meth:`true_pose` and :meth:`wheel_angles` are the simulator's ground truth, for tests and
    encoders.

    Args:
        arena: The room, in whose frame the world is built (see
            :func:`~rl_hardware.virtual.world.build_world`).
        start: The start pose ``(x, y, theta)``.
        params: The drive's settings. A wheel base that differs from the model's is reported with a
            warning, not refused: it is how a calibration error is emulated.
        motor: The motors' truth; default the one ``params`` believes.
        robot_xml: A robot MJCF file; None for the packaged base.
        seed: Seeds the sonars' amplitude jitter, one stream each, spawned from it.
        echo_model: The sonars' transducer and air.
    """

    def __init__(
        self,
        arena: Arena,
        start: ArrayLike,
        *,
        params: DriveParams = DEFAULT_PARAMS,
        motor: MotorModel | None = None,
        robot_xml: str | Path | None = None,
        seed: int | np.random.SeedSequence = 0,
        echo_model: TransducerModel = HC_SR04_MODEL,
    ) -> None:
        import mujoco

        self.arena = arena
        self.params = params
        self.motor = (
            motor if motor is not None else MotorModel(params.max_wheel_speed, params.dead_zone)
        )
        self.model: mujoco.MjModel = build_world(arena, robot_xml)
        self.data: mujoco.MjData = mujoco.MjData(self.model)
        self.geometry: RobotGeometry = robot_geometry(self.model)
        self._warn_on_mismatch()
        self._timestep_ns = timestep_ns(self.model)
        self._steps = 0
        self._closed = False
        model = self.model
        self._base_qpos = int(model.jnt_qposadr[model.body("base").jntadr[0]])
        self._wheel_qpos = [
            int(model.joint(name).qposadr[0]) for name in ("left_wheel", "right_wheel")
        ]
        self._motors = [int(model.actuator(name).id) for name in ("left_motor", "right_motor")]
        self._place(np.asarray(start, dtype=float))

        self.clock = VirtualClock()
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
        mujoco.mj_forward(self.model, self.data)

    def _wire_sonars(self, seed: int | np.random.SeedSequence, echo_model: TransducerModel) -> None:
        import mujoco

        names = [
            self.model.site(i).name
            for i in range(self.model.nsite)
            if self.model.site(i).name.startswith(SONAR_PREFIX)
        ]
        root = seed if isinstance(seed, np.random.SeedSequence) else np.random.SeedSequence(seed)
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

    def _wire_leds(self) -> None:
        offset = 2 * len(self.sonar_pins)
        for i in range(self.model.ngeom):
            name = self.model.geom(i).name
            if not name.startswith(LED_PREFIX):
                continue
            lit = self.model.geom_rgba[i].copy()
            dark = np.append(lit[:3] * LED_DIM, lit[3])
            self.led_pins[name.removeprefix(LED_PREFIX)] = offset
            self.model.geom_rgba[i] = dark
            self.chip.listen(offset, partial(self._show_led, i, lit, dark))
            offset += 1

    def _show_led(
        self, geom: int, lit: NDArray[np.float32], dark: NDArray[np.float32], value: bool, _: int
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

    def _step_physics(self) -> None:
        import mujoco

        radius = self.geometry.wheel_radius
        for channel, actuator in zip((LEFT_CHANNEL, RIGHT_CHANNEL), self._motors, strict=True):
            self.data.ctrl[actuator] = self.motor.speed(self.board.duty(channel)) / radius
        mujoco.mj_step(self.model, self.data)
        self._steps += 1

    # --- Ground truth --------------------------------------------------------------------------

    def true_pose(self) -> NDArray[np.float64]:
        """The base's pose ``(x, y, theta)`` in the arena's frame, from the physics."""
        i = self._base_qpos
        w, qx, qy, qz = self.data.qpos[i + 3 : i + 7]
        theta = math.atan2(2.0 * (w * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        return np.array([self.data.qpos[i], self.data.qpos[i + 1], theta])

    def wheel_angles(self) -> NDArray[np.float64]:
        """The ``(left, right)`` wheel angles in radians, forward positive, since the start."""
        return np.array([self.data.qpos[i] for i in self._wheel_qpos])

    def sonar_pose(self, name: str) -> tuple[NDArray[np.float64], float]:
        """Sonar ``name``'s ``(origin, axis)`` in the arena's plane now: ``(2,)`` metres and the
        direction it points in radians."""
        site = self._sites[name]
        xmat = self.data.site_xmat[site]
        return self.data.site_xpos[site][:2].copy(), math.atan2(xmat[3], xmat[0])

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
