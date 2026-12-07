"""The robot's navigation loop on its own estimate: SLAM's pose and map feed the planner.

``slam_navigator`` holds :class:`SlamNavigator`, which turns one encoder reading and one lidar
scan into one command (the scan-matching front end, then the navigator on a view of its grid),
:class:`LostDetector`, which stops the robot when the front end stops accepting matches, and
:class:`SlamNavigatorParams`. It runs on the robot: it imports NumPy, ``rl_navigation.sim``'s
geometry, kinematics, sensors and odometry, and the cores of ``estimation``, ``mapping``,
``planning`` and ``slam``, never the Gymnasium layer, the planning comparison or a desk tool that
scores against the simulator's truth (``tests/test_import_footprint.py`` holds it to that).
"""

from rl_navigation.autonomy.slam_navigator import (
    START_COVARIANCE,
    LostDetector,
    Slam,
    SlamNavigator,
    SlamNavigatorParams,
)

__all__ = [
    "START_COVARIANCE",
    "LostDetector",
    "Slam",
    "SlamNavigator",
    "SlamNavigatorParams",
]
