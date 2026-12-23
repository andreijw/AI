"""Explore on the SLAM front end's own pose and map: drive to frontiers until none is left.

One :meth:`SlamExplorer.step` per control period takes an encoder reading and a lidar scan and
returns a :class:`~rl_navigation.planning.follower.Command`, as
:meth:`~rl_navigation.autonomy.slam_navigator.SlamNavigator.step` does, with the goal chosen by a
:class:`~rl_navigation.planning.explorer.FrontierExplorer` in between:

1. :meth:`SlamNavigator.perceive`: predict, update, the lost check and the map's refresh.
2. The explorer decides on this step's map (its cheap checks, at most one evaluation) and gives
   the navigator a new goal when the target changes.
3. :meth:`SlamNavigator.command`: so a new target is driven to on the step it is chosen.

The robot is still while starting (no scan mapped yet) and stops for good once the exploration
is ``"complete"``, has timed out or the robot is ``"lost"``; then SLAM is run no more.

Imports NumPy, ``rl_navigation.sim``, ``rl_navigation.planning`` and the ``slam`` core, through
:mod:`~rl_navigation.autonomy.slam_navigator`.
"""

from numpy.typing import ArrayLike

from rl_navigation.autonomy.driving import STOP
from rl_navigation.autonomy.slam_navigator import (
    START_COVARIANCE,
    SlamNavigator,
    SlamNavigatorParams,
)
from rl_navigation.planning.explorer import EXPLORING, STARTING, ExplorerParams, FrontierExplorer
from rl_navigation.planning.follower import Command, FollowerParams
from rl_navigation.planning.navigator import NavigatorParams
from rl_navigation.sim.odometry import WheelOdometry
from rl_navigation.sim.sensors import RangeSensor
from rl_navigation.slam.scan_matching import ScanMatchSettings


class SlamExplorer:
    """Frontier exploration on a :class:`SlamNavigator` built without a goal (see the module
    docstring).

    Args:
        loop: The navigation loop; this explorer is its only caller and sets its goal.
        params: The explorer's settings; None uses the defaults.

    Raises:
        ValueError: A loop whose navigator has a goal or whose params have a ``goal_radius``, or a
            frontier ``robot_radius`` other than the navigator's.
    """

    def __init__(self, loop: SlamNavigator, params: ExplorerParams | None = None) -> None:
        params = ExplorerParams() if params is None else params
        navigator = loop.navigator
        if navigator.goal is not None:
            raise ValueError(
                "SlamExplorer needs a loop built without a goal: the explorer sets it, got a goal "
                f"at {navigator.goal.tolist()}."
            )
        if loop.params.goal_radius is not None:
            raise ValueError(
                "SlamExplorer needs a loop without a goal_radius: a frontier target is not an "
                f"arrival, got goal_radius={loop.params.goal_radius}."
            )
        if params.frontier.robot_radius != navigator.params.robot_radius:
            raise ValueError(
                f"the frontiers' robot_radius ({params.frontier.robot_radius}) must be the "
                f"navigator's ({navigator.params.robot_radius})."
            )
        self._loop = loop
        self._explorer = FrontierExplorer(params, navigator.follower_params)

    @classmethod
    def build(
        cls,
        sensor: RangeSensor,
        odometry: WheelOdometry,
        start: ArrayLike,
        navigator_params: NavigatorParams,
        follower: FollowerParams,
        arena_size: tuple[float, float],
        *,
        start_covariance: ArrayLike = START_COVARIANCE,
        settings: ScanMatchSettings | None = None,
        params: SlamNavigatorParams | None = None,
        explorer: ExplorerParams | None = None,
        planning_box: tuple[float, float, float, float] | None = None,
    ) -> "SlamExplorer":
        """The explorer on :meth:`SlamNavigator.build`'s loop with no goal (the same arguments,
        but ``explorer``, the explorer's settings).

        Raises:
            ValueError: What :meth:`SlamNavigator.build` raises, or a frontier ``robot_radius``
                other than the navigator's.
        """
        loop = SlamNavigator.build(
            sensor,
            odometry,
            start,
            None,
            navigator_params,
            follower,
            arena_size,
            start_covariance=start_covariance,
            settings=settings,
            params=params,
            planning_box=planning_box,
        )
        return cls(loop, explorer)

    @property
    def loop(self) -> SlamNavigator:
        """The navigation loop (read it; :meth:`step` is its only caller)."""
        return self._loop

    @property
    def explorer(self) -> FrontierExplorer:
        """The frontier explorer (read it)."""
        return self._explorer

    @property
    def status(self) -> str:
        """The explorer's status (:mod:`~rl_navigation.planning.explorer`)."""
        return self._explorer.status

    def step(self, wheel_travel: ArrayLike, readings: ArrayLike) -> Command:
        """This control period's command from the encoders' ``(left, right)`` travel since the
        last step and the lidar's scan.

        Raises:
            ValueError: A bad encoder reading or scan (see :meth:`SlamNavigator.perceive`).
        """
        if self.status not in (STARTING, EXPLORING):
            return STOP
        loop, explorer = self._loop, self._explorer
        ready = loop.perceive(wheel_travel, readings)
        if loop.halted:
            explorer.halt(loop.navigator)
            return STOP
        # Without a target the explorer has cleared the navigator's goal: its command is zero.
        explorer.step(loop.world_map, loop.pose, loop.navigator, ready=ready)
        return loop.command()
