"""The virtual robot goes to places on a saved map (``python -m rl_hardware.virtual --map FILE.npz
--go-to NAME [--go-to NAME ...]``): the robot runtime's localize session and go-to legs
(:mod:`rl_hardware.runtime.localize`) on the virtual robot's hardware
(:class:`~rl_hardware.virtual.hardware.SimHardware`), run by the executive
(:mod:`~rl_hardware.runtime.executive`) behind the command arbiter, so ``--map`` runs the steps a
robot runs.

:func:`going_to` builds the session from the start pose the robot is told (the room's, plus
``--start-error``), never from the simulator's truth, with one leg for each place. The session's
noise is its own (:func:`localize_stream`): a second session on a map is not a replay of the first,
whose robot drew from the room's second stream. MCL draws from a stream the robot spawns for it
(:meth:`~rl_hardware.virtual.robot.VirtualRobot.spawn_rng`). :func:`route_refusal` refuses a route
whose place the map refuses before the robot moves, and :func:`outcome` is the line the command line
prints for the last leg run.

Imports :mod:`rl_hardware.runtime.localize`, and with it MCL and the planner: the command line imports
this module only for ``--map``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

from rl_hardware.runtime.executive import TaskEnd
from rl_hardware.runtime.localize import (
    NO_PATH,
    REFUSED,
    REFUSED_STATUS,
    GoToTask,
    LocalizeStepParams,
    MapSession,
    go_to_session,
    go_to_tasks,
)

# The go-to step's types come through it: autonomy and mapping stay its own imports
# (tests/test_source_conventions.py).
if TYPE_CHECKING:
    from rl_hardware.runtime.executive import TaskReport
    from rl_hardware.runtime.localize import SavedMap
    from rl_hardware.virtual.hardware import SimHardware

__all__ = ["going_params", "going_to", "localize_stream", "outcome", "route_refusal"]


def localize_stream(seed: int) -> np.random.SeedSequence:
    """The seed of the robot's noise in a session on a saved map in room ``seed``: the room's third
    stream, beside the layout's and the exploring robot's (:func:`rl_hardware.virtual.launch.room`),
    which are left as they were."""
    return np.random.SeedSequence(seed).spawn(3)[2]


def going_params(hardware: SimHardware, start: ArrayLike) -> LocalizeStepParams:
    """What the go-to step is told on ``hardware``: the start pose ``start``, the robot model's
    footprint and the drive's settings."""
    x, y, theta = (float(value) for value in np.asarray(start, dtype=float))
    robot = hardware.robot
    return LocalizeStepParams(
        start_pose=(x, y, theta), robot_radius=robot.geometry.footprint_radius, drive=robot.params
    )


def going_to(
    hardware: SimHardware,
    saved: SavedMap,
    places: Sequence[tuple[str, ArrayLike]],
    start: ArrayLike,
) -> tuple[MapSession, list[GoToTask]]:
    """The session on ``saved``, on ``hardware``'s lidar and encoders, told :func:`going_params`
    (MCL's generator is a new stream of the robot's), and a leg for each ``(name, place)`` in order.

    Raises:
        ValueError: The filter's: no room for its particles around ``start``.
    """
    session = go_to_session(
        saved,
        hardware.lidar.sensor,
        hardware.encoders.odometry,
        going_params(hardware, start),
        hardware.robot.spawn_rng(),
    )
    return session, go_to_tasks(session, places)


def route_refusal(session: MapSession, places: Sequence[tuple[str, ArrayLike]]) -> str | None:
    """The line refusing the route, for its first place the map refuses (the map is frozen, so this
    is known before the robot moves), or None."""
    for name, place in places:
        problem = session.problem(place)
        if problem is not None:
            return f"cannot go to {name}: {REFUSED} ({problem})"
    return None


def outcome(task: GoToTask, report: TaskReport, true_pose: ArrayLike) -> tuple[str, bool]:
    """The line that says how the leg ``task`` ended (its ``report``), and whether it reached its
    place: reached, with how far ``true_pose`` (where the robot stopped, by the simulator) is from
    the place; replaced by a task asked for since; refused; lost; no path; timed out; or still
    under way when the run ended."""
    name, at, result = task.name, report.ended_ns / 1e9, report.result
    if result.end is TaskEnd.SUCCEEDED:
        distance = float(np.hypot(*(np.asarray(true_pose)[:2] - task.goal[:2])))
        return (
            f"went to {name}: reached at {at:.1f} s ({task.steps} steps); {distance:.2f} m from "
            "the place (true pose)",
            True,
        )
    if result.end is TaskEnd.REPLACED:
        return f"went to {name}: {result.reason} at {at:.1f} s", False
    if result.end is TaskEnd.UNFINISHED:
        return f"went to {name}: still {task.status} when the run ended at {at:.1f} s", False
    if task.status == REFUSED_STATUS:
        return f"cannot go to {name}: {result.reason}", False
    if result.end is TaskEnd.TIMED_OUT:
        return f"went to {name}: {result.reason}, at {at:.1f} s: the drive is halted", False
    if task.status == NO_PATH:
        return f"no path to {name} at {at:.1f} s: the drive is halted", False
    return f"{result.reason} at {at:.1f} s: the drive is halted", False
