"""The virtual robot explores on its own (``python -m rl_hardware.virtual --explore``): the robot
runtime's exploring step (:class:`~rl_hardware.runtime.explore.ExploreStep`) on the virtual robot's
hardware (:class:`~rl_hardware.virtual.hardware.SimHardware`), run by
:func:`~rl_hardware.runtime.runner.run_virtual`, so ``--explore`` runs the step a robot runs.

:func:`exploring_step` builds the step from the room's start pose and size, as a robot is told
them, never from the simulator's truth. :class:`KeyedStep` answers the viewer's keys around it: they
reach it as :attr:`Sensors.events <rl_hardware.runtime.contract.Sensors.events>` through an
:class:`~rl_hardware.runtime.contract.Inbox`, read at the next tick. Enter halts the drive and Home
resumes it (both in one tick: the halt wins); End plays a pattern on the robot's first LED while
the robot drives on; the motion keys are ignored. :func:`finished` says when a run may stop: the
exploration has ended (complete, timed out or lost) and the wheels have stopped.

Imports :mod:`rl_hardware.runtime.explore`, and with it SLAM and the planner: the command line imports
this module only for ``--explore``.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Protocol

import numpy as np
from numpy.typing import ArrayLike

from rl_hardware.led import Pattern
from rl_hardware.runtime.contract import Outputs, RobotStep, Sensors
from rl_hardware.runtime.explore import ExploreStep, ExploreStepParams
from rl_hardware.virtual.key_script import KEYS

if TYPE_CHECKING:
    from rl_hardware.virtual.hardware import SimHardware
    from rl_navigation.sim.geometry import Arena

__all__ = ["KeyedStep", "exploring_params", "exploring_step", "finished"]


def exploring_params(hardware: SimHardware, start: ArrayLike, arena: Arena) -> ExploreStepParams:
    """What the exploring step is told on ``hardware``: the start pose ``start`` and ``arena``'s
    size, the robot model's footprint and the drive's settings."""
    x, y, theta = (float(value) for value in np.asarray(start, dtype=float))
    robot = hardware.robot
    return ExploreStepParams(
        start_pose=(x, y, theta),
        arena_size=(float(arena.width), float(arena.height)),
        robot_radius=robot.geometry.footprint_radius,
        drive=robot.params,
    )


def exploring_step(hardware: SimHardware, start: ArrayLike, arena: Arena) -> ExploreStep:
    """The exploring step on ``hardware``'s lidar and encoders, told :func:`exploring_params`."""
    params = exploring_params(hardware, start, arena)
    return ExploreStep.build(hardware.lidar.sensor, hardware.encoders.odometry, params)


class KeyedStep:
    """A robot step that answers the viewer's keys around ``step`` (see the module docstring).

    Args:
        step: The step that drives; it sees every tick as it came, events included.
        blink: The pattern End plays.
        light: The light it plays on; None for a robot without one (End does nothing).
    """

    def __init__(self, step: RobotStep, blink: Pattern, light: str | None) -> None:
        self._step = step
        self._blink = blink
        self._light = light

    def step(self, now_ns: int, sensors: Sensors) -> Outputs:
        """The step's outputs, with the keys pressed since the last tick added."""
        outputs = self._step.step(now_ns, sensors)
        pressed = {name for name, code in KEYS.items() if code in sensors.events}
        lights = outputs.lights
        if "blink" in pressed and self._light is not None:
            lights = {**lights, self._light: self._blink}
        return dataclasses.replace(
            outputs,
            halt=outputs.halt or "halt" in pressed,
            resume=outputs.resume or "resume" in pressed,
            lights=lights,
        )


class _Ended(Protocol):
    @property
    def ended(self) -> bool: ...


class _Turning(Protocol):
    @property
    def speeds(self) -> tuple[float, float]: ...


def finished(step: _Ended, drive: _Turning) -> bool:
    """Whether the exploration of ``step`` has ended and ``drive``'s wheels have stopped."""
    return step.ended and drive.speeds == (0.0, 0.0)
