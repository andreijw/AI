"""The navigation simulator as a robot: velocity commands in, a scan and odometry out each period.

:class:`SimRobot` is what the sim bridge node (:mod:`rl_ros.nodes.sim_bridge`) runs, built by
:func:`seeded_robot` on one of the exploration comparison's layouts. It is one
implementation of :class:`Robot`; a robot in MuJoCo would be another. Each :meth:`SimRobot.tick`
does what ``rl_navigation.exploration_comparison.episodes.run_episode`` does between two steps of
the loop, in the same order on the same generators:

1. Drive one ``period`` with the last command (none on the first tick): clamped to ``v_max`` and
   ``omega_max``, and zero once ``cmd_timeout`` has passed since it was received (stop wins, as
   ``rl_hardware.drive.DifferentialDrive``'s watchdog does); a command that is not finite is a
   stop (NaN would pass the clamp). The world steps it on
   ``world_rng``.
2. Read the encoders on ``encoder_rng`` (:meth:`~rl_navigation.sim.odometry.WheelOdometry.read`,
   the executed command) and integrate them into the odometry pose
   (:class:`~rl_ros.convert.OdomIntegrator`). The odometry frame starts at the robot's start, as
   a base's does where it boots, not at the map's origin.
3. Read the lidar on ``world_rng``; scan and odometry carry the tick's time.

A collision leaves the robot where it was (the world refuses the move) and is latched in
:attr:`SimRobot.collided`. The true pose is returned for display and tests only; nothing in the
navigation loop reads it.

Imports NumPy, ``rl_navigation.sim`` and :mod:`rl_ros.convert`.
"""

import math
from collections import Counter
from dataclasses import dataclass
from typing import NamedTuple, Protocol

import numpy as np
from numpy.typing import ArrayLike

from rl_navigation.sim.geometry import Arena, FloatArray
from rl_navigation.sim.layouts import LayoutParams, generate_layout
from rl_navigation.sim.odometry import WheelOdometry
from rl_navigation.sim.sensors import ROBOT_LIDAR_BEAMS, RangeSensor, lidar
from rl_navigation.sim.streams import LAYOUT_STREAM, episode_rngs
from rl_navigation.sim.world import MAX_TURN_PER_STEP, World
from rl_ros.convert import OdomIntegrator, check_positive, nanoseconds, scan_from_readings
from rl_ros.messages import Odom, Scan


@dataclass(frozen=True)
class SimRobotParams:
    """The simulated robot's settings (the sim bridge node's ROS parameters).

    Args:
        v_max: Top forward speed in m/s; faster commands are clamped.
        omega_max: Top turn rate in rad/s; faster commands are clamped. ``omega_max * period``
            must not exceed :data:`~rl_navigation.sim.world.MAX_TURN_PER_STEP`, the turn the
            world's collision check follows.
        period: The tick in seconds: the lidar's period and the world's step.
        cmd_timeout: Seconds after which a command no longer drives (0.5 s; the maintainer's
            choice, 2026-12-09).
        wheel_base: The wheels' distance in metres, for the encoders and the odometry.

    Raises:
        ValueError: A value that is not positive and finite, or too fast a turn for the period.
    """

    v_max: float = 0.5
    omega_max: float = 2.0
    period: float = 0.1
    cmd_timeout: float = 0.5
    wheel_base: float = WheelOdometry.wheel_base

    def __post_init__(self) -> None:
        for name in ("v_max", "omega_max", "period", "cmd_timeout", "wheel_base"):
            check_positive("SimRobotParams", name, getattr(self, name))
        if self.omega_max * self.period > MAX_TURN_PER_STEP:
            raise ValueError(
                f"SimRobotParams omega_max * period is {self.omega_max * self.period:.3g} rad, more "
                f"than MAX_TURN_PER_STEP={MAX_TURN_PER_STEP} rad that the world's collision check "
                "follows: lower omega_max or the period."
            )


class RobotTick(NamedTuple):
    """One tick of a robot: its scan, its odometry, its true pose and whether it collided."""

    scan: Scan
    odom: Odom
    true_pose: FloatArray
    collided: bool


class Robot(Protocol):
    """What the sim bridge drives: commands in, a tick out per period."""

    def on_cmd_vel(self, v: float, omega: float, now_ns: int) -> None: ...

    def tick(self, now_ns: int) -> RobotTick: ...


class SimRobot:
    """The navigation simulator as a :class:`Robot` (see the module docstring).

    Args:
        arena: The arena.
        start: ``(3,)`` the robot's true start pose.
        sensor: Its lidar (evenly spaced single rays, as a scan describes them).
        params: Its settings.
        world_rng: The world's generator (lidar noise and wheel slip).
        encoder_rng: The encoders' generator.
        odometry: The encoders' model; ``WheelOdometry`` at ``params.wheel_base`` by default.

    Raises:
        ValueError: An odometry model of another wheel base, or a start pose the world refuses.
    """

    def __init__(
        self,
        arena: Arena,
        start: ArrayLike,
        sensor: RangeSensor,
        params: SimRobotParams,
        world_rng: np.random.Generator,
        encoder_rng: np.random.Generator,
        *,
        odometry: WheelOdometry | None = None,
    ) -> None:
        odometry = WheelOdometry(wheel_base=params.wheel_base) if odometry is None else odometry
        if odometry.wheel_base != params.wheel_base:
            raise ValueError(
                f"SimRobot's odometry has wheel_base {odometry.wheel_base}, its params "
                f"{params.wheel_base}."
            )
        start_pose = np.array(start, dtype=np.float64).reshape(3)
        self.params = params
        self._world = World(arena, sensor, start_pose, start_pose[:2], dt=params.period)
        self._odometry = odometry
        self._integrator = OdomIntegrator(params.wheel_base)
        self._world_rng = world_rng
        self._encoder_rng = encoder_rng
        self._command = (0.0, 0.0)
        self._command_ns: int | None = None
        self._ticked = False
        self._collided = False
        self.dropped: Counter[str] = Counter()  # commands refused: "command_not_finite"

    @property
    def collided(self) -> bool:
        """Whether the robot has hit anything (latched)."""
        return self._collided

    def on_cmd_vel(self, v: float, omega: float, now_ns: int) -> None:
        """Take a command, clamped to the robot's limits; it drives until ``cmd_timeout``. One
        that is not finite is a stop, counted in ``dropped["command_not_finite"]``."""
        limits = self.params
        if not (math.isfinite(v) and math.isfinite(omega)):
            self.dropped["command_not_finite"] += 1
            v = omega = 0.0
        self._command = (
            float(np.clip(v, -limits.v_max, limits.v_max)),
            float(np.clip(omega, -limits.omega_max, limits.omega_max)),
        )
        self._command_ns = now_ns

    def tick(self, now_ns: int) -> RobotTick:
        """Drive one period with the standing command (not on the first tick), then read the
        encoders and the lidar."""
        collided = False
        if self._ticked:
            v, omega = self._standing_command(now_ns)
            motion = self._world.step(v, omega, self._world_rng)
            collided = motion.collided
            self._collided = self._collided or collided
            travel = self._odometry.read(
                motion.v, motion.omega, self.params.period, self._encoder_rng
            )
            self._integrator.advance(travel)
        self._ticked = True
        readings, _ = self._world.read_sensors(self._world_rng)
        scan = scan_from_readings(readings, self._world.sensor, now_ns)
        return RobotTick(scan, Odom(now_ns, self._integrator.pose), self._world.pose, collided)

    def _standing_command(self, now_ns: int) -> tuple[float, float]:
        if self._command_ns is None:
            return (0.0, 0.0)
        if now_ns - self._command_ns >= nanoseconds(self.params.cmd_timeout):
            return (0.0, 0.0)
        return self._command


def seeded_layout(seed: int) -> tuple[Arena, tuple[float, float, float]]:
    """The exploration comparison's 5 x 5 m layout ``seed`` and its start pose."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, LAYOUT_STREAM]))
    layout = generate_layout(rng, LayoutParams())
    start = layout.start
    return layout.arena, (float(start[0]), float(start[1]), float(start[2]))


def seeded_robot(seed: int, params: SimRobotParams) -> SimRobot:
    """A :class:`SimRobot` on :func:`seeded_layout` ``(seed)`` with the robot's 360-beam lidar,
    on the exploration comparison's world and encoder streams of ``seed``."""
    arena, start = seeded_layout(seed)
    world_rng, encoder_rng = episode_rngs(seed)
    sensor = lidar(num_beams=ROBOT_LIDAR_BEAMS)
    return SimRobot(arena, start, sensor, params, world_rng, encoder_rng)
