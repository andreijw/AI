"""The virtual robot goes to a place on a saved map (``python -m rl_hardware.virtual --map FILE.npz
--go-to NAME``): the robot runtime's go-to step (:func:`~rl_hardware.runtime.localize.go_to_step`)
on the virtual robot's hardware (:class:`~rl_hardware.virtual.hardware.SimHardware`), run by
:func:`~rl_hardware.runtime.runner.run_virtual` behind the command arbiter, so ``--map`` runs the
step a robot runs.

:func:`going_to` builds the step from the start pose the robot is told (the room's, plus
``--start-error``), never from the simulator's truth. The session's noise is its own
(:func:`localize_stream`): a second session on a map is not a replay of the first, whose robot drew
from the room's second stream. MCL draws from a stream the robot spawns for it
(:meth:`~rl_hardware.virtual.robot.VirtualRobot.spawn_rng`). :class:`Timed` keeps when the go-to
ended, and :func:`outcome` is the line the command line prints.

Imports :mod:`rl_hardware.runtime.localize`, and with it MCL and the planner: the command line imports
this module only for ``--map``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

from rl_hardware.runtime.localize import (
    LOST,
    NO_PATH,
    REACHED,
    REFUSED,
    TIMEOUT,
    GoTo,
    LocalizeStepParams,
    go_to_step,
)

# The go-to step's types come through it: autonomy and mapping stay its own imports
# (tests/test_source_conventions.py).
if TYPE_CHECKING:
    from rl_hardware.runtime.contract import Outputs, Sensors
    from rl_hardware.runtime.localize import MapNavigator, SavedMap
    from rl_hardware.runtime.steering import SteeringStep
    from rl_hardware.virtual.hardware import SimHardware

__all__ = ["Timed", "going_params", "going_to", "localize_stream", "outcome"]


def localize_stream(seed: int) -> np.random.SeedSequence:
    """The seed of the robot's noise in a session on a saved map in room ``seed``: the room's third
    stream, beside the layout's and the exploring robot's (:func:`rl_hardware.virtual.cli.room`),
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


def going_to(hardware: SimHardware, saved: SavedMap, place: ArrayLike, start: ArrayLike) -> Timed:
    """The go-to step to ``place`` on ``saved``, on ``hardware``'s lidar and encoders, told
    :func:`going_params`; MCL's generator is a new stream of the robot's."""
    step = go_to_step(
        saved,
        place,
        hardware.lidar.sensor,
        hardware.encoders.odometry,
        going_params(hardware, start),
        hardware.robot.spawn_rng(),
    )
    return Timed(step)


class Timed:
    """A go-to step that keeps the time of the first tick at which it had ended.

    Args:
        inner: The step (read it; :meth:`step` is its only caller).
    """

    def __init__(self, inner: SteeringStep) -> None:
        self.inner = inner
        self.ended_ns: int | None = None

    @property
    def loop(self) -> MapNavigator:
        """The localize loop the go-to drives (read it)."""
        steering = self.inner.steering
        if not isinstance(steering, GoTo):
            raise TypeError(f"Timed steps a go-to, got {type(steering).__name__}")
        return steering.loop

    @property
    def status(self) -> str:
        """The go-to's status."""
        return self.inner.status

    @property
    def ended(self) -> bool:
        """Whether the go-to has ended."""
        return self.inner.ended

    @property
    def steps(self) -> int:
        """How many times the loop has been stepped."""
        return self.inner.steps

    def step(self, now_ns: int, sensors: Sensors) -> Outputs:
        """The step's outputs this tick, noting the time once it has ended."""
        outputs = self.inner.step(now_ns, sensors)
        if self.ended_ns is None and self.inner.ended:
            self.ended_ns = now_ns
        return outputs


def outcome(
    go_to: Timed, name: str, place: ArrayLike, true_pose: ArrayLike, now_ns: int
) -> tuple[str, bool]:
    """The line that says how the go-to to ``name`` ended, and whether it reached the place:
    reached, with how far ``true_pose`` (where the robot stopped, by the simulator) is from
    ``place``; lost; no path; timed out; refused; or still under way when the run ended at
    ``now_ns``."""
    status = go_to.status
    at = (now_ns if go_to.ended_ns is None else go_to.ended_ns) / 1e9
    if status == REACHED:
        distance = float(np.hypot(*(np.asarray(true_pose)[:2] - np.asarray(place)[:2])))
        return (
            f"went to {name}: reached at {at:.1f} s ({go_to.steps} steps); {distance:.2f} m from "
            "the place (true pose)",
            True,
        )
    if status.startswith(REFUSED):
        return f"cannot go to {name}: the map refuses the place ({status[len(REFUSED) :]})", False
    endings = {
        LOST: f"localization lost at {at:.1f} s: the drive is stopped",
        NO_PATH: f"no path to {name} at {at:.1f} s: the drive is stopped",
        TIMEOUT: f"went to {name}: not there after {go_to.steps} steps, at {at:.1f} s: the drive "
        "is stopped",
    }
    still = f"went to {name}: still {status} when the run ended at {at:.1f} s"
    return endings.get(status, still), False
