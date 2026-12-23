"""The robot's navigation loop on its own estimate: SLAM's pose and map feed the planner.

``slam_navigator`` holds :class:`SlamNavigator`, which turns one encoder reading and one lidar
scan into one command (the scan-matching front end, then a :class:`GoalDrive` on a view of its
grid), :class:`LostDetector`, which stops the robot when the front end stops accepting matches,
and :class:`SlamNavigatorParams`. ``driving`` holds :class:`GoalDrive`, the command half of a
loop on its own estimate: the navigator, its arrival latch and its replan after a pose jump. ``slam_explorer`` holds :class:`SlamExplorer`, the same loop with
its goal set by a :class:`~rl_navigation.planning.explorer.FrontierExplorer`: it explores until
no frontier is left. They run on the robot: it imports NumPy, ``rl_navigation.sim``'s
geometry, kinematics, sensors and odometry, and the cores of ``estimation``, ``mapping``,
``planning`` and ``slam``, never the Gymnasium layer, the planning comparison or a desk tool that
scores against the simulator's truth (``tests/test_import_footprint.py`` holds it to that).
"""

from rl_navigation.autonomy.driving import GoalDrive
from rl_navigation.autonomy.slam_explorer import SlamExplorer
from rl_navigation.autonomy.slam_navigator import (
    START_COVARIANCE,
    LostDetector,
    Slam,
    SlamNavigator,
    SlamNavigatorParams,
)

__all__ = [
    "START_COVARIANCE",
    "GoalDrive",
    "LostDetector",
    "Slam",
    "SlamExplorer",
    "SlamNavigator",
    "SlamNavigatorParams",
]
