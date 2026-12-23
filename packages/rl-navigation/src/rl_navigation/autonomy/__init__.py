"""The robot's navigation loops on their own estimate: the planner drives on what the robot itself
perceives.

``slam_navigator`` holds :class:`SlamNavigator`, which turns one encoder reading and one lidar
scan into one command (the scan-matching front end, then a :class:`GoalDrive` on a view of its
grid), and :class:`SlamNavigatorParams`. ``map_navigator`` holds :class:`MapNavigator`, the
localize loop: MCL on a map saved in an earlier session, a check that the scan still agrees with
the map, and the same drive, with :class:`MapNavigatorParams`. ``driving`` holds
:class:`GoalDrive`, the command half both share: the navigator, its arrival latch, its replan after
a pose jump, ``go_to`` with the place check, and the loops' statuses. ``lost`` holds
:class:`LostDetector`, the lost rule both halt by. ``slam_explorer`` holds :class:`SlamExplorer`,
the SLAM loop with its goal set by a :class:`~rl_navigation.planning.explorer.FrontierExplorer`:
it explores until no frontier is left. They run on the robot: they import NumPy,
``rl_navigation.sim``'s geometry, kinematics, sensors and odometry, and the cores of
``estimation``, ``mapping``, ``planning`` and ``slam`` (the localize loop no SLAM module), never
the Gymnasium layer, the planning comparison or a desk tool that scores against the simulator's
truth (``tests/test_import_footprint.py`` holds them to that).
"""

from rl_navigation.autonomy.driving import START_COVARIANCE, GoalDrive
from rl_navigation.autonomy.lost import LostDetector
from rl_navigation.autonomy.map_navigator import MapNavigator, MapNavigatorParams
from rl_navigation.autonomy.slam_explorer import SlamExplorer
from rl_navigation.autonomy.slam_navigator import Slam, SlamNavigator, SlamNavigatorParams

__all__ = [
    "START_COVARIANCE",
    "GoalDrive",
    "LostDetector",
    "MapNavigator",
    "MapNavigatorParams",
    "Slam",
    "SlamExplorer",
    "SlamNavigator",
    "SlamNavigatorParams",
]
