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
   pose it was last given: the estimate before this step, which the loop hands to
   :meth:`~GoalDrive.remember`. When the new estimate lies more than ``lookahead + v_max dt`` from
   that one, the robot may have left the window, and the follower's progress would lag behind it,
   so that it turned back; the drive replans from the new pose instead
   (:meth:`~rl_navigation.planning.navigator.Navigator.invalidate`). The distance is measured from
   the last estimate, not from this step's prediction, which is already up to ``v_max dt`` ahead of
   it: a correction of 0.16 m on top of a 0.05 m prediction leaves the window too. A heading
   correction moves no projection and replans nothing.
3. **Plan and follow** with the :class:`~rl_navigation.planning.navigator.Navigator` on the map.

The loop decides whether to command at all (lost, nothing mapped yet); this module only drives.

Imports ``rl_navigation.planning`` and ``rl_navigation.sim.geometry``'s types.
"""

import math

from numpy.typing import ArrayLike

from rl_navigation.planning.follower import Command, FollowerParams
from rl_navigation.planning.navigator import Navigator, NavigatorParams, PlanningMap
from rl_navigation.sim.geometry import FloatArray

#: The zero command: a loop that may not drive commands it.
STOP = Command(0.0, 0.0)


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

    @property
    def navigator(self) -> Navigator:
        return self._navigator

    @property
    def reached(self) -> bool:
        """Whether the estimate has arrived within ``goal_radius`` of the navigator's current goal
        (always False without a ``goal_radius``): the drive commands zero until the navigator is
        retargeted, to another goal or the same one."""
        goal = self._navigator.goal
        return goal is not None and goal is self._reached

    def remember(self, pose: FloatArray) -> None:
        """Keep ``pose``, the estimate the navigator was last given, to measure this step's jump
        from (the loop calls this before it moves the estimate)."""
        self._previous = pose

    def command(self, pose: FloatArray, world_map: PlanningMap) -> Command:
        """This step's command on the estimate ``pose`` ``(x, y, theta)``: zero once arrived,
        otherwise the navigator's, replanned first after a jump."""
        if self._arrived(pose):
            return STOP
        if math.hypot(*(pose[:2] - self._previous[:2])) > self._jump:
            self._navigator.invalidate()
        return self._navigator.command(pose, world_map)

    def _arrived(self, pose: FloatArray) -> bool:
        """Whether the drive has reached its goal, latching the arrival at ``pose``."""
        radius, goal = self.goal_radius, self._navigator.goal
        if radius is None or goal is None:
            return False
        if not self.reached and math.hypot(*(pose[:2] - goal)) < radius:
            self._reached = goal
        return self.reached
