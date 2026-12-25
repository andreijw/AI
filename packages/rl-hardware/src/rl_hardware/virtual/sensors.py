"""The virtual robot's lidar, wheel encoders and camera, read as their drivers would be read on the
robot.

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

:class:`VirtualPersonSensor` is a camera with a person detector, for ``--follow``: it sees the
simulated person (:class:`~rl_hardware.virtual.person.WalkingPerson`) from the true poses, takes a
frame every ``CameraSettings.period_ns`` on the robot's clock (a repeating action, which reads the
poses and the person only) and delivers each ``latency_ns`` later, stamped with its capture time,
as a :class:`~rl_hardware.perception.detection.DetectionReader`. Its noise and dropouts come from
the stream it is given, never from the robot's (:func:`~rl_hardware.virtual.person.person_stream`).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from rl_hardware.perception.detection import Detection
from rl_hardware.values import check_non_negative, check_positive, check_positive_int
from rl_navigation.sim.geometry import segment_hits
from rl_navigation.sim.kinematics import wrap_angle
from rl_navigation.sim.odometry import WheelOdometry
from rl_navigation.sim.sensors import ROBOT_LIDAR_BEAMS, RangeSensor, lidar

if TYPE_CHECKING:
    from rl_hardware.virtual.person import WalkingPerson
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


@dataclass(frozen=True)
class CameraSettings:
    """The virtual camera's settings: a wide webcam with a person detector on the robot's GPU.

    Attributes:
        fov: The horizontal field of view, radians, about the camera's axis (the base's x axis).
        max_range: The farthest the detector finds a person, metres from the camera.
        period_ns: Time between two frames (10 frames a second).
        latency_ns: Time from a frame's capture to its detections' delivery.
        bearing_std: The bearing's noise, radians (standard deviation).
        range_std: The range's noise, relative to the range (standard deviation).
        dropout: The chance that a frame misses a person it could see.
        mount_x: How far ahead of the base's origin the camera sits, metres; the line of sight, the
            field of view and the range are about it, the detections about the base's origin.
        label: The label the detector gives the person.

    Raises:
        ValueError: A setting the camera cannot use, naming it.
    """

    fov: float = math.radians(62.0)
    max_range: float = 6.0
    period_ns: int = 100_000_000
    latency_ns: int = 100_000_000
    bearing_std: float = 0.02
    range_std: float = 0.05
    dropout: float = 0.1
    mount_x: float = 0.1
    label: str = "person"

    def __post_init__(self) -> None:
        check_positive("CameraSettings", "fov", self.fov)
        check_positive("CameraSettings", "max_range", self.max_range)
        check_positive_int("CameraSettings", "period_ns", self.period_ns)
        for name in ("latency_ns", "bearing_std", "range_std", "mount_x"):
            check_non_negative("CameraSettings", name, getattr(self, name))
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"CameraSettings dropout must be in [0, 1), got {self.dropout}.")
        if not self.label:
            raise ValueError("CameraSettings label must not be empty.")


class VirtualPersonSensor:
    """A camera on the virtual robot that detects ``person`` (see the module docstring).

    A frame holds the person when it is within the field of view and the range of the camera, and
    the straight line from the camera to the person's centre crosses no obstacle of the arena (the
    person's own radius is not counted: its centre is what a detector's box points at); it is then
    dropped with the chance ``dropout``, else reported with noise on its bearing and range about the
    base's origin. Frames are taken from ``period_ns`` after the camera is built.

    Args:
        robot: The robot it is mounted on.
        person: The person it looks for.
        rng: The noise's and dropouts' stream (:func:`~rl_hardware.virtual.person.person_stream`).
        settings: The camera's settings.
    """

    def __init__(
        self,
        robot: VirtualRobot,
        person: WalkingPerson,
        rng: np.random.Generator,
        settings: CameraSettings | None = None,
    ) -> None:
        self.settings = CameraSettings() if settings is None else settings
        self.person = person
        self._robot = robot
        self._rng = rng
        # The frames still in flight (at most latency / period + 1) and the newest delivered.
        held = self.settings.latency_ns // self.settings.period_ns + 2
        self._frames: deque[tuple[int, tuple[Detection, ...]]] = deque(maxlen=held)
        robot.every(self.settings.period_ns, self._capture)

    def _capture(self) -> None:
        now = self._robot.clock.now_ns()
        self._frames.append((now, self.frame(now)))

    def frame(self, now_ns: int) -> tuple[Detection, ...]:
        """What a frame taken now, stamped ``now_ns``, holds; it draws from the camera's stream when
        the person is in view."""
        settings = self.settings
        x, y, theta = (float(value) for value in self._robot.true_pose())
        target = self.person.position(now_ns)
        camera = np.array(
            [x + settings.mount_x * math.cos(theta), y + settings.mount_x * math.sin(theta)]
        )
        dx, dy = (float(value) for value in target - camera)
        off_axis = abs(float(wrap_angle(math.atan2(dy, dx) - theta)))
        if (
            off_axis > settings.fov / 2
            or math.hypot(dx, dy) > settings.max_range
            or segment_hits(self._robot.arena, camera, target, 0.0)
        ):
            return ()
        if self._rng.random() < settings.dropout:
            return ()
        bx, by = float(target[0]) - x, float(target[1]) - y
        bearing = math.atan2(by, bx) - theta + self._rng.normal(0.0, settings.bearing_std)
        distance = math.hypot(bx, by) * (1.0 + self._rng.normal(0.0, settings.range_std))
        return (
            Detection(
                settings.label,
                float(wrap_angle(bearing)),
                max(distance, 1e-3),
                now_ns,
            ),
        )

    def read(self) -> tuple[Detection, ...] | None:
        """The newest frame delivered since the last read (taken ``latency_ns`` ago or earlier), or
        None when none has been."""
        now = self._robot.clock.now_ns()
        newest = None
        while self._frames and self._frames[0][0] + self.settings.latency_ns <= now:
            newest = self._frames.popleft()[1]
        return newest
