"""The virtual robot explores on its own (``python -m rl_hardware.virtual --explore``): the robot
runtime's SLAM session (:class:`~rl_hardware.runtime.explore.SlamSession`) on the virtual robot's
hardware (:class:`~rl_hardware.virtual.hardware.SimHardware`), run by
:func:`~rl_hardware.runtime.runner.run_virtual`, so ``--explore`` runs the step a robot runs.

:func:`exploring_session` builds the session from the room's start pose and size, as a robot is told
them, never from the simulator's truth. The viewer's keys share the drive with it through the command
arbiter (:func:`rl_hardware.virtual.cli.explore`, :class:`~rl_hardware.virtual.keys.KeySource`).
:func:`finished` says when a run may stop: the exploration has ended (complete, timed out or lost) and
the wheels have stopped.

Imports :mod:`rl_hardware.runtime.explore`, and with it SLAM and the planner: the command line imports
this module only for ``--explore``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

import numpy as np
from numpy.typing import ArrayLike

from rl_hardware.runtime.explore import ExploreStepParams, SlamSession

if TYPE_CHECKING:
    from rl_hardware.virtual.hardware import SimHardware
    from rl_navigation.sim.geometry import Arena

__all__ = ["exploring_params", "exploring_session", "finished"]


def exploring_params(hardware: SimHardware, start: ArrayLike, arena: Arena) -> ExploreStepParams:
    """What the SLAM session is told on ``hardware``: the start pose ``start`` and ``arena``'s
    size, the robot model's footprint and the drive's settings."""
    x, y, theta = (float(value) for value in np.asarray(start, dtype=float))
    robot = hardware.robot
    return ExploreStepParams(
        start_pose=(x, y, theta),
        arena_size=(float(arena.width), float(arena.height)),
        robot_radius=robot.geometry.footprint_radius,
        drive=robot.params,
    )


def exploring_session(hardware: SimHardware, start: ArrayLike, arena: Arena) -> SlamSession:
    """The SLAM session on ``hardware``'s lidar and encoders, told :func:`exploring_params`."""
    params = exploring_params(hardware, start, arena)
    return SlamSession.build(hardware.lidar.sensor, hardware.encoders.odometry, params)


class _Ended(Protocol):
    @property
    def ended(self) -> bool: ...


class _Turning(Protocol):
    @property
    def speeds(self) -> tuple[float, float]: ...


def finished(step: _Ended, drive: _Turning) -> bool:
    """Whether ``step`` (an exploration, an executive's list) has ended and ``drive``'s wheels have
    stopped."""
    return step.ended and drive.speeds == (0.0, 0.0)
