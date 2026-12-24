"""Drive to a goal on a loop's own estimate: the command half of a navigation loop.

:class:`GoalDrive` turns one pose estimate and the planner's map into one
:class:`~rl_navigation.planning.follower.Command`, whatever made the estimate (the scan-matching
front end of :class:`~rl_navigation.autonomy.slam_navigator.SlamNavigator` today):

1. **Arrival.** With a ``goal_radius``, once the estimate is closer than it to the navigator's
   goal, the drive has :attr:`~GoalDrive.reached` it and commands zero until the navigator is
   retargeted, even to the same goal (a robot pushed off its goal goes back when the goal is sent
   again). The latch holds the goal array by identity: a retarget makes a new one.
2. **Pose jumps.** The follower projects the robot onto its path within ``[progress, progress +
   lookahead + v_max dt]`` (0.20 m with the defaults), where ``progress`` is the projection of the
   pose it was last given: the estimate the drive last commanded from, which
   :meth:`~GoalDrive.command` keeps, or the one the loop hands to :meth:`~GoalDrive.remember`
   since (the estimate before this step; a loop perceiving while halted hands none). When the new
   estimate lies more than ``lookahead + v_max dt`` from that one, the robot may have left the
   window, and the follower's progress would lag behind it, so that it turned back; the drive
   replans from the new pose instead
   (:meth:`~rl_navigation.planning.navigator.Navigator.invalidate`). The distance is measured from
   the last estimate, not from this step's prediction, which is already up to ``v_max dt`` ahead of
   it: a correction of 0.16 m on top of a 0.05 m prediction leaves the window too. A heading
   correction moves no projection and replans nothing.
3. **Plan and follow** with the :class:`~rl_navigation.planning.navigator.Navigator` on the map.

The loop decides whether to command at all (nothing mapped yet, still settling); once it finds the
robot lost it calls :meth:`~GoalDrive.halt`, after which the drive commands zero until a
:meth:`~GoalDrive.reanchor`.

**Goals and status.** :meth:`GoalDrive.go_to` sets a goal unless the loop found a problem with the
place (:func:`place_problem_on`, which reads :func:`~rl_navigation.mapping.saved_map.place_problem`
off the planner's map); :attr:`GoalDrive.status` is one of the statuses below, which an executive
maps one to one onto a task's outcome. ``"starting"`` and ``"settling"`` are the loops' own (a SLAM
loop before its first mapped scan, a localize loop before its estimate is trusted).

Imports NumPy, ``rl_navigation.planning``, ``rl_navigation.mapping.saved_map`` and
``rl_navigation.sim.geometry``'s types.
"""

import math

import numpy as np
from numpy.typing import ArrayLike

from rl_navigation.mapping.saved_map import PlaceProblem, place_problem
from rl_navigation.planning.follower import Command, FollowerParams
from rl_navigation.planning.navigator import (
    NO_PATH,
    Navigator,
    NavigatorParams,
    OccupancyMap,
    PlanningMap,
)
from rl_navigation.sim.geometry import FloatArray

#: The zero command: a loop that may not drive commands it.
STOP = Command(0.0, 0.0)

#: The start pose's covariance a loop's ``build`` gives its front end: 5 cm, 5 cm and 0.05 rad of
#: standard deviation, ``run_trial``'s start error, under which ``SLAM-4`` was judged.
START_COVARIANCE = np.diag(np.square([0.05, 0.05, 0.05]))

#: Where a loop stands. ``STARTING``: a SLAM loop before its first mapped scan; ``SETTLING``: a
#: localize loop before its estimate is trusted; ``IDLE``: no goal; ``DRIVING``: on the way;
#: ``REACHED``: arrived (latched until the next goal); ``NO_PATH``: the planner found none on its
#: last command (the navigator's own ``"no_path"``); ``LOST``: halted, until a reanchor.
STARTING, SETTLING, IDLE, DRIVING, REACHED = "starting", "settling", "idle", "driving", "reached"
LOST = "lost"
__all__ = [
    "DRIVING",
    "IDLE",
    "LOST",
    "NO_PATH",
    "REACHED",
    "SETTLING",
    "STARTING",
    "START_COVARIANCE",
    "STOP",
    "GoalDrive",
    "check_goal_radius",
    "place_problem_on",
]


def place_problem_on(
    world_map: OccupancyMap, xy: ArrayLike, clearance: float
) -> PlaceProblem | None:
    """:func:`~rl_navigation.mapping.saved_map.place_problem` on the planner's map as it is now:
    its grid's occupied and observed cells, within its box."""
    occupancy = world_map.occupancy
    return place_problem(
        occupancy.occupied(),
        np.asarray(occupancy.observed),
        occupancy.resolution,
        occupancy.origin,
        world_map.box,
        xy,
        clearance,
    )


def check_goal_radius(radius: float | None, name: str) -> float | None:
    """``radius`` if it is None or positive and finite.

    Raises:
        ValueError: Any other ``radius``, naming it ``name``.
    """
    if radius is not None and not (math.isfinite(radius) and radius > 0.0):
        raise ValueError(f"{name} must be positive and finite or None, got {radius}.")
    return radius


class GoalDrive:
    """The navigator, its arrival latch and its replan after a pose jump (see the module
    docstring).

    Args:
        goal: ``(2,)`` the goal in the map frame, or None for none yet (the drive commands zero
            until :meth:`Navigator.retarget` gives one).
        navigator_params: The navigator's settings.
        follower: The follower's settings (``lookahead + v_max dt``, the follower's projection
            window, is how far the estimate may move in one step without a replan).
        start: ``(3,)`` the estimate the loop starts from, the first remembered pose.
        goal_radius: The arrival rule, in metres (> 0), or None (the default) for none.

    Raises:
        ValueError: A ``goal_radius`` that is not positive and finite.
    """

    def __init__(
        self,
        goal: ArrayLike | None,
        navigator_params: NavigatorParams,
        follower: FollowerParams,
        start: FloatArray,
        *,
        goal_radius: float | None = None,
    ) -> None:
        self.goal_radius = check_goal_radius(goal_radius, "GoalDrive goal_radius")
        self._navigator = Navigator(goal, navigator_params, follower)
        self._jump = follower.lookahead + follower.v_max * follower.dt
        self._previous = start
        # The navigator's goal array the estimate arrived at, if any: kept by identity, since a
        # retarget makes a new array, so that even the same goal sent again clears the latch.
        self._reached: FloatArray | None = None
        # The goal array the last command found no path to, by identity as the latch is.
        self._no_path: FloatArray | None = None
        # The goal array :meth:`go_to` gave a radius of its own, and that radius, by identity too:
        # a retarget by anyone else (the explorer's) makes a new array, which it does not cover.
        self._own_radius: tuple[FloatArray, float] | None = None
        self._halted = False

    @property
    def navigator(self) -> Navigator:
        return self._navigator

    @property
    def window(self) -> float:
        """``lookahead + v_max dt`` in metres: an estimate that moves farther in one step replans."""
        return self._jump

    @property
    def halted(self) -> bool:
        """Whether :meth:`halt` was called: the drive commands zero until a :meth:`reanchor`."""
        return self._halted

    @property
    def status(self) -> str:
        """``"lost"`` once halted, ``"idle"`` without a goal, ``"reached"`` once arrived,
        ``"no_path"`` when the last command to this goal found no path, else ``"driving"``."""
        goal = self._navigator.goal
        if self._halted:
            return LOST
        if goal is None:
            return IDLE
        if self.reached:
            return REACHED
        return NO_PATH if goal is self._no_path else DRIVING

    @property
    def reached(self) -> bool:
        """Whether the estimate has arrived within the arrival radius of the navigator's current
        goal (the radius :meth:`go_to` gave that goal, else ``goal_radius``; always False with
        neither): the drive commands zero until the navigator is retargeted, to another goal or the
        same one."""
        goal = self._navigator.goal
        return goal is not None and goal is self._reached

    def go_to(
        self, goal: ArrayLike, problem: PlaceProblem | None, *, goal_radius: float | None = None
    ) -> PlaceProblem | None:
        """Drive to ``goal`` ``(x, y)`` unless the loop found ``problem`` with the place: then
        nothing changes and the problem is returned. A goal clears the arrival latch, even the same
        goal again; it does not undo a halt. ``goal_radius`` is this goal's arrival radius in
        metres, in place of the drive's own, until the next goal (a SLAM loop's go-to, on a loop
        the explorer needs without one); None for the drive's.

        Raises:
            ValueError: A ``goal_radius`` that is not positive and finite.
        """
        radius = check_goal_radius(goal_radius, "GoalDrive.go_to goal_radius")
        if problem is not None:
            return problem
        self._navigator.retarget(goal)
        target = self._navigator.goal
        self._own_radius = None if radius is None or target is None else (target, radius)
        return None

    def halt(self) -> None:
        """Stop: every later :meth:`command` is zero (the loop found the robot lost), until a
        :meth:`reanchor`."""
        self._halted = True

    def reanchor(self) -> None:
        """The estimate was put where the robot was carried (back to its start): a halt is lifted
        and the next command replans from the new estimate. The goal and an arrival are kept."""
        self._halted = False
        self._navigator.invalidate()

    def remember(self, pose: FloatArray) -> None:
        """Keep ``pose``, the estimate the navigator was last given, to measure this step's jump
        from (the loop calls this before it moves the estimate)."""
        self._previous = pose

    def command(self, pose: FloatArray, world_map: PlanningMap) -> Command:
        """This step's command on the estimate ``pose`` ``(x, y, theta)``: zero once arrived,
        otherwise the navigator's, replanned first after a jump; zero while halted."""
        if self._halted or self._arrived(pose):
            return STOP
        if math.hypot(*(pose[:2] - self._previous[:2])) > self._jump:
            self._navigator.invalidate()
        self._previous = pose  # the pose the follower is given, the next jump's reference
        command = self._navigator.command(pose, world_map)
        self._no_path = self._navigator.goal if self._navigator.status == NO_PATH else None
        return command

    def _arrived(self, pose: FloatArray) -> bool:
        """Whether the drive has reached its goal, latching the arrival at ``pose``."""
        radius, goal = self.goal_radius, self._navigator.goal
        if self._own_radius is not None and goal is self._own_radius[0]:
            radius = self._own_radius[1]
        if radius is None or goal is None:
            return False
        if not self.reached and math.hypot(*(pose[:2] - goal)) < radius:
            self._reached = goal
        return self.reached
