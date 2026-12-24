"""The settings the robot runtime's navigation steps share: the control period SLAM, MCL and the
follower are tuned for, the scan timeout, the shortest drive watchdog they accept, and the
navigator's and the follower's settings for a drive (:func:`navigation_params`). The exploring step
(:mod:`~rl_hardware.runtime.explore`), the go-to step (:mod:`~rl_hardware.runtime.localize`) and
the check of a place saved for a later session all plan with these.

One of the navigation-task modules of ``rl_hardware`` allowed to import ``rl_navigation.planning``
(``tests/test_source_conventions.py``): ``rl_hardware.runtime`` does not import it.
"""

import math

from rl_hardware.drive import DriveParams
from rl_navigation.planning import FollowerParams, NavigatorParams, tuned_params

#: How often a navigation step is stepped by default: SLAM's, MCL's and the follower's period. It
#: is its own value, not the runner's default period, so a change to the runner does not retune the
#: follower.
EXPLORE_PERIOD_NS = 100_000_000
#: The shortest drive watchdog a navigation step accepts: two of its periods. Its command is sent
#: every tick, but a tick can be delayed (a sonar's reading, a slow SLAM step), and a watchdog that
#: fires then stops the robot between two of the step's periods.
MIN_WATCHDOG_NS = 2 * EXPLORE_PERIOD_NS
#: The distance in metres the robot may need to stop from its top speed: about the follower's
#: lookahead, so it stops within the stretch of path it has checked.
STOPPING_DISTANCE = 0.15
#: The fastest turn the explorer asks for, rad/s.
MAX_TURN_RATE = 2.0
#: How long without a scan before the step asks for a stop: ``rl_ros``'s ``scan_timeout``.
DEFAULT_SCAN_TIMEOUT_NS = 300_000_000


def speed_limits(
    params: DriveParams, stopping_distance: float = STOPPING_DISTANCE
) -> tuple[float, float]:
    """The top speed and turn rate ``(v_max, omega_max)`` to explore at with a drive's settings.

    ``v_max`` is the drive's top speed, capped where the drive cannot stop within
    ``stopping_distance``: ``sqrt(2 max_accel stopping_distance)``. ``omega_max`` is
    :data:`MAX_TURN_RATE`, capped at a turn in place at the top wheel speed,
    ``2 max_wheel_speed / wheel_base``.
    """
    v_max = min(params.max_wheel_speed, math.sqrt(2.0 * params.max_accel * stopping_distance))
    omega_max = min(MAX_TURN_RATE, 2.0 * params.max_wheel_speed / params.odometry.wheel_base)
    return v_max, omega_max


def check_watchdog(params: DriveParams) -> None:
    """Refuse a drive whose watchdog is shorter than :data:`MIN_WATCHDOG_NS`.

    Raises:
        ValueError: The watchdog is too short, with the shortest one accepted.
    """
    if params.watchdog_ns < MIN_WATCHDOG_NS:
        raise ValueError(
            f"a navigation step needs a watchdog of at least {MIN_WATCHDOG_NS // 1_000_000} ms, "
            f"got {params.watchdog_ns / 1e6:g} ms: a tick delayed by a sensor's reading would let "
            "it stop the robot between two of the step's periods."
        )


def navigation_params(
    drive: DriveParams, period_ns: int, robot_radius: float
) -> tuple[NavigatorParams, FollowerParams]:
    """The navigator's and the follower's settings for a robot of ``robot_radius`` on ``drive``,
    stepped every ``period_ns``: :func:`~rl_navigation.planning.tuned_params` at the drive's
    :func:`speed_limits`. Exploring, going to a place and checking a place a later session will go
    to all plan with these."""
    v_max, omega_max = speed_limits(drive)
    return tuned_params(v_max, omega_max, period_ns / 1e9, robot_radius=robot_radius)
