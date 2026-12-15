"""The virtual robot's lidar and wheel encoders, read as their drivers would be read on the robot.

:class:`VirtualLidar` scans the arena from the base's true pose with a
:class:`~rl_navigation.sim.sensors.RangeSensor`, as the sonars cast their rays into the arena, and
returns what the range sensor's reading contract describes. :class:`VirtualEncoders` returns the
wheels' travel since the last read, from the physics' wheel angles, with the encoder noise of
:meth:`WheelOdometry.noisy <rl_navigation.sim.odometry.WheelOdometry.noisy>`: the reading contract of
:class:`~rl_navigation.sim.odometry.WheelOdometry`. Both draw from a stream of their own,
:meth:`VirtualRobot.spawn_rng <rl_hardware.virtual.robot.VirtualRobot.spawn_rng>` unless given one,
so adding them leaves the sonars' streams as they were.

The lidar sits at the base's centre and a scan is taken at one instant: the robot does not move
during it. Reading either sensor does not wait on the clock, so it may be done from anywhere but a
scheduled action (the robot's rules, :mod:`rl_hardware.virtual.robot`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from rl_navigation.sim.odometry import WheelOdometry
from rl_navigation.sim.sensors import ROBOT_LIDAR_BEAMS, RangeSensor, lidar

if TYPE_CHECKING:
    from rl_hardware.virtual.robot import VirtualRobot


class VirtualLidar:
    """A lidar on the virtual robot's base.

    Args:
        robot: The robot it is mounted on.
        sensor: The beams, limits and noise; None for :func:`~rl_navigation.sim.sensors.lidar`
            with :data:`~rl_navigation.sim.sensors.ROBOT_LIDAR_BEAMS` beams. Its ``mount_radius``
            must be 0: the lidar is at the base's centre.
        rng: The noise's stream; None for the robot's next (:meth:`VirtualRobot.spawn_rng`).

    Raises:
        ValueError: A sensor off the base's centre.
    """

    def __init__(
        self,
        robot: VirtualRobot,
        sensor: RangeSensor | None = None,
        rng: np.random.Generator | None = None,
    ) -> None:
        sensor = lidar(num_beams=ROBOT_LIDAR_BEAMS) if sensor is None else sensor
        if sensor.mount_radius != 0.0:
            raise ValueError(
                f"The virtual lidar sits at the base's centre: mount_radius must be 0, got "
                f"{sensor.mount_radius}."
            )
        self.sensor = sensor
        self._robot = robot
        self._rng = robot.spawn_rng() if rng is None else rng

    def read(self) -> NDArray[np.float64]:
        """One scan from the base's pose now: ``(N,)`` metres in the sensor's mount order, within
        its limits, its ``max_range`` where nothing answers (the range sensor's reading contract)."""
        readings, _ = self.sensor.read(self._robot.arena, self._robot.true_pose(), self._rng)
        return readings


class VirtualEncoders:
    """The virtual robot's wheel encoders.

    Args:
        robot: The robot whose wheels they count.
        odometry: The noise; None for the drive's own (``robot.params.odometry``).
        rng: The noise's stream; None for the robot's next (:meth:`VirtualRobot.spawn_rng`).
    """

    def __init__(
        self,
        robot: VirtualRobot,
        odometry: WheelOdometry | None = None,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.odometry = robot.params.odometry if odometry is None else odometry
        self._robot = robot
        self._rng = robot.spawn_rng() if rng is None else rng
        self._angles = robot.wheel_angles()

    def read(self) -> NDArray[np.float64]:
        """The ``(left, right)`` travel in metres since the last read (or since built), forward
        positive, with the encoders' noise: :class:`WheelOdometry`'s reading contract."""
        angles = self._robot.wheel_angles()
        travel = (angles - self._angles) * self._robot.geometry.wheel_radius
        self._angles = angles
        return self.odometry.noisy(travel, self._rng)
