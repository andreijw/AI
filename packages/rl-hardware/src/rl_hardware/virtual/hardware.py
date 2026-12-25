"""The virtual robot as a robot runtime's hardware: :class:`SimHardware` builds a
:class:`~rl_hardware.virtual.robot.VirtualRobot` and the
:class:`~rl_hardware.runtime.hardware.HardwareBundle` a robot step runs on, so the step that runs here
runs unchanged on a robot's own bundle.

The bundle holds the robot's drive, a :class:`~rl_hardware.virtual.sensors.VirtualLidar` and
:class:`~rl_hardware.virtual.sensors.VirtualEncoders` (made in that order from the robot's noise
streams, as ``--explore`` makes them), and the robot code's own sonar and LED drivers by the model's
names (:func:`~rl_hardware.virtual.drivers.robot_drivers`), and with a simulated person a
:class:`~rl_hardware.virtual.sensors.VirtualPersonSensor` as the detector ``"camera"``, its noise
drawn from a seed of its own so that every other stream is as without it. The drive's settings are
the robot's own :class:`~rl_hardware.drive.DriveParams`, required: a simulation on
:data:`DEFAULT_PARAMS <rl_hardware.virtual.robot.DEFAULT_PARAMS>` would ramp at 1.0 m/s^2 whatever
the robot does.

Run it with :func:`~rl_hardware.runtime.runner.run_virtual` and :attr:`SimHardware.robot` as the
world, or with :func:`~rl_hardware.runtime.runner.run_robot` on the robot's clock (waiting on it runs
the physics). A :class:`~rl_hardware.fake_gpio.PacedClock` keeps either to the wall clock, for a
person watching; it counts the wall clock from when it is made, so the time the build takes (the
MuJoCo model) is counted as passed, and the run's first moments are not paced.
"""

from __future__ import annotations

import contextlib
from pathlib import Path
from typing import TYPE_CHECKING, Self

import numpy as np
from numpy.typing import ArrayLike

from rl_hardware.audio.fake_speaker import FakeSpeaker
from rl_hardware.audio.speaker import Speaker
from rl_hardware.drive import DriveParams
from rl_hardware.fake_gpio import VirtualClock
from rl_hardware.runtime.hardware import HardwareBundle
from rl_hardware.virtual.drivers import robot_drivers
from rl_hardware.virtual.person import person_stream
from rl_hardware.virtual.robot import VirtualRobot
from rl_hardware.virtual.sensors import (
    CameraSettings,
    VirtualEncoders,
    VirtualLidar,
    VirtualPersonSensor,
)

if TYPE_CHECKING:
    from rl_hardware.virtual.person import WalkingPerson
    from rl_navigation.sim.geometry import Arena


class SimHardware:
    """A virtual robot and its hardware bundle, closed together; use :meth:`build`.

    Attributes:
        robot: The virtual robot: the world :func:`~rl_hardware.runtime.runner.run_virtual` advances.
        lidar: The bundle's lidar.
        encoders: The bundle's encoders.
        bundle: The robot's parts, as a runner reaches them.
        camera: The bundle's detector ``"camera"``, seeing the simulated person; None without one.
    """

    def __init__(
        self,
        robot: VirtualRobot,
        lidar: VirtualLidar,
        encoders: VirtualEncoders,
        bundle: HardwareBundle,
        drivers: contextlib.ExitStack,
        camera: VirtualPersonSensor | None = None,
    ) -> None:
        self.robot = robot
        self.lidar = lidar
        self.encoders = encoders
        self.bundle = bundle
        self.camera = camera
        self._drivers = drivers

    @property
    def person(self) -> WalkingPerson | None:
        """The simulated person, or None."""
        return self.robot.person

    @classmethod
    def build(
        cls,
        arena: Arena,
        start: ArrayLike,
        params: DriveParams,
        *,
        robot_xml: str | Path | None = None,
        seed: int | np.random.SeedSequence = 0,
        clock: VirtualClock | None = None,
        speaker: Speaker | None = None,
        person: WalkingPerson | None = None,
        person_seed: int | np.random.SeedSequence | None = None,
        camera: CameraSettings | None = None,
    ) -> SimHardware:
        """A virtual robot in ``arena`` at ``start`` with the drive ``params``, and its bundle.

        Args:
            arena: The room.
            start: The robot's start pose ``(x, y, theta)``.
            params: The robot's own drive settings (no default: see the module docstring).
            robot_xml: A robot MJCF file; None for the packaged base.
            seed: Seeds the robot's noise streams (:class:`~rl_hardware.virtual.robot.VirtualRobot`).
            clock: The robot's clock, at time 0; None for a new
                :class:`~rl_hardware.fake_gpio.VirtualClock`.
            speaker: The bundle's speaker, which stays the caller's to close; None for a
                :class:`~rl_hardware.audio.fake_speaker.FakeSpeaker` on the robot's clock, which
                records what it is given and is closed with the hardware.
            person: A simulated person in the room, seen by the camera; None for neither.
            person_seed: Seeds the camera's noise and dropouts; None for
                :func:`~rl_hardware.virtual.person.person_stream` of an int ``seed`` (a
                ``SeedSequence`` seed needs it given: its children are the robot's streams).
            camera: The camera's settings; None for :class:`CameraSettings`' defaults.

        Raises:
            RobotModelError: The robot model breaks the contract.
            ValueError: What :class:`~rl_hardware.virtual.robot.VirtualRobot` refuses; a person on a
                robot seeded by a ``SeedSequence`` without ``person_seed``.
        """
        if person is not None and person_seed is None:
            if not isinstance(seed, int):
                raise ValueError(
                    "A person on a robot seeded by a SeedSequence needs person_seed: the camera's "
                    "stream cannot be drawn from the robot's without shifting them."
                )
            person_seed = person_stream(seed)
        robot = VirtualRobot(
            arena, start, params=params, robot_xml=robot_xml, seed=seed, clock=clock, person=person
        )
        stack = contextlib.ExitStack()  # unwinds the drivers, then the robot
        stack.callback(robot.close)
        try:
            lidar = VirtualLidar(robot)
            encoders = VirtualEncoders(robot)
            sonars, leds = stack.enter_context(robot_drivers(robot))
            if speaker is None:
                speaker = stack.enter_context(FakeSpeaker(robot.clock))
            sensor = None
            if person is not None:  # after every stream of the robot's: they stay as they were
                rng = np.random.default_rng(person_seed)
                sensor = VirtualPersonSensor(robot, person, rng, camera)
            bundle = HardwareBundle(
                drive=robot.drive,
                lidar=lidar,
                encoders=encoders,
                range_finders=sonars,
                lights=leds,
                speaker=speaker,
                detectors={} if sensor is None else {"camera": sensor},
            )
        except BaseException:
            stack.close()
            raise
        return cls(robot, lidar, encoders, bundle, stack, sensor)

    def close(self) -> None:
        """Release the drivers, then close the robot. Closing twice is a no-op."""
        self._drivers.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
