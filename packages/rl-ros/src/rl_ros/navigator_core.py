"""The navigator node's logic over :mod:`rl_navigation.autonomy`, with no ROS and no clock.

:class:`NavigatorCore` takes what the node receives (laser scans, odometry poses, goals, timer
ticks), each with the node's ``now_ns``, and returns what it should publish. It never reads a
clock, so every rule here is tested with hand-made times.

- **Clocked by the scan.** The loop steps once per scan: :meth:`SlamNavigator.perceive
  <rl_navigation.autonomy.SlamNavigator.perceive>` maps the scan it is given, so a step without a
  new scan would map the same scan twice. A scan that arrives while the last step is still running
  is handled by the node's queue (depth 1: the latest wins), and the wheel travel spans whatever
  was dropped.
- **Odometry by stamp.** The odometry poses of the last ``odom_buffer`` seconds are kept, and a
  scan is paired with the pose at its own stamp (:func:`~rl_ros.convert.interpolate_pose` between
  the two around it). A scan newer than the latest odometry waits up to one ``control_period``
  for it, then is dropped; one older than the buffer is dropped. The wheel travel since the last
  stepped scan (:func:`~rl_ros.convert.wheel_travel_from_odometry`) and ``map -> odom`` both come
  from that pose.
- **The mode**, chosen once: :class:`NavigateMode` (:class:`~rl_navigation.autonomy.SlamNavigator`
  with a ``goal_radius``; a goal is applied between perceive and command, once per new goal,
  since a retarget drops the plan) or :class:`ExploreMode`
  (:class:`~rl_navigation.autonomy.SlamExplorer`, which ignores goals). The ``loop_factory``
  builds it on the first scan, whose geometry is the sensor model; a later scan of another
  geometry is dropped.
- **Stop wins.** :meth:`NavigatorCore.on_tick` is the watchdog: zero once ``scan_timeout`` has
  passed since the last stepped scan was *received* (stamps only order the scans and find their
  odometry), status ``stale`` until a scan steps again. An odometry move faster than ``v_max``
  allows, plus ``jump_margin`` (a restarted base), is lost for good, as the loop's own lost rule is.
  The time in that allowance is capped at ``scan_timeout + control_period``: the longest a command
  of this navigator stays in force after the last odometry (no scan steps without its odometry,
  and the watchdog's zero comes ``scan_timeout`` after the last stepped scan's receipt, with one
  period of slack for transport). Without the cap a 6.2 s outage allowed 3.2 m, and a restarted
  bridge 2.2 m away got commands (TESTING.md ``ROS-3``, 2027-01-01). The cap assumes this
  navigator alone drives the base: after a long gap ``jump_margin`` must also cover the base's
  stopping distance after a zero, and a base driven by something else reads as lost.

Imports NumPy, ``rl_navigation``'s robot side (``autonomy``, ``planning``, ``sim``) and
:mod:`rl_ros.convert`.
"""

import math
import statistics
from collections import Counter, deque
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Protocol

import numpy as np
from numpy.typing import ArrayLike

from rl_navigation.autonomy import SlamExplorer, SlamNavigator, SlamNavigatorParams
from rl_navigation.mapping.grid import OccupancyGrid
from rl_navigation.planning import Command, tuned_params
from rl_navigation.planning.explorer import ExplorerParams, FrontierExplorer
from rl_navigation.sim.geometry import FloatArray
from rl_navigation.sim.odometry import WheelOdometry
from rl_navigation.sim.sensors import RangeSensor
from rl_ros.convert import (
    NS_PER_SECOND,
    check_positive,
    compose,
    interpolate_pose,
    invert,
    nanoseconds,
    readings_from_scan,
    sensor_from_scan,
    wheel_travel_from_odometry,
)
from rl_ros.messages import Goal, Odom, Scan

STOP = Command(0.0, 0.0)
MODES = ("navigate", "explore")
#: The frame goals must be given in: the SLAM map's, whose origin is the arena's corner.
MAP_FRAME = "map"
#: How far the median scan interval may stray from ``control_period`` before it is warned about.
PERIOD_TOLERANCE = 0.2
_PERIOD_SAMPLES = 20


@dataclass(frozen=True)
class NavigatorCoreParams:
    """The navigator node's settings (its ROS parameters).

    Args:
        start_pose: ``(x, y, yaw)`` where the robot starts, in the map frame.
        arena_size: ``(width, height)`` in metres of the arena from ``(0, 0)``, whole cells of the
            SLAM grid; goals must lie in it.
        mode: ``"navigate"`` (to goals) or ``"explore"`` (frontiers, goals ignored).
        wheel_base: The wheels' distance in metres, for the encoders' noise model.
        v_max: Top forward speed in m/s.
        omega_max: Top turn rate in rad/s.
        control_period: The scan period in seconds: the follower's ``dt``, and how long a scan
            may wait for its odometry.
        scan_timeout: Seconds after the last stepped scan was received at which the watchdog
            commands zero (0.3 s, three periods; the maintainer's choice, 2026-12-09).
        odom_buffer: Seconds of odometry kept for pairing with scans.
        jump_margin: Metres beyond ``v_max`` times the elapsed time (at most ``scan_timeout +
            control_period``; see the module docstring) that an odometry move may span before it
            counts as a jump (0.05 m; the maintainer's choice, 2026-12-09). After a long gap it
            must also cover the base's stopping distance after a zero.
        goal_radius: The arrival radius in metres in navigate mode (0.2 m, the simulator's
            ``World`` goal radius; the maintainer's choice, 2026-12-09).
        last_resort: Whether an exploring robot may, before it reports ``complete``, squeeze
            through gaps, its edge about a centimetre from an obstacle anywhere on the way there
            (:mod:`rl_navigation.planning.explorer`, step 5). Off by default: turn it on once the
            robot is known to follow a path more closely than that (the maintainer's choice,
            2026-12-13).

    Raises:
        ValueError: An unknown mode, or a value that is not positive and finite (``jump_margin``
            may be 0).
    """

    start_pose: tuple[float, float, float]
    arena_size: tuple[float, float]
    mode: str = "navigate"
    wheel_base: float = WheelOdometry.wheel_base
    v_max: float = 0.5
    omega_max: float = 2.0
    control_period: float = 0.1
    scan_timeout: float = 0.3
    odom_buffer: float = 1.0
    jump_margin: float = 0.05
    goal_radius: float = 0.2
    last_resort: bool = False

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"NavigatorCoreParams mode must be one of {MODES}, got {self.mode!r}.")
        for name in (
            "wheel_base",
            "v_max",
            "omega_max",
            "control_period",
            "scan_timeout",
            "odom_buffer",
            "goal_radius",
        ):
            check_positive("NavigatorCoreParams", name, getattr(self, name))
        if not (math.isfinite(self.jump_margin) and self.jump_margin >= 0.0):
            raise ValueError(
                f"NavigatorCoreParams jump_margin must be at least 0, got {self.jump_margin}."
            )
        for side in self.arena_size:
            check_positive("NavigatorCoreParams", "arena_size", side)


class Mode(Protocol):
    """How the core drives: a SLAM navigation loop, and what sets its goal."""

    @property
    def loop(self) -> SlamNavigator: ...

    @property
    def status(self) -> str: ...

    def set_goal(self, goal: FloatArray) -> None: ...

    def step(self, wheel_travel: ArrayLike, readings: ArrayLike) -> Command: ...


class NavigateMode:
    """To goals: a :class:`SlamNavigator`, whose navigator is retargeted between perceive and
    command when a goal message has come, and only then (a retarget drops the plan). Every goal
    message retargets, the same goal again included: that clears the loop's ``reached``, so a
    robot pushed off the goal it reached drives back when the goal is sent again."""

    def __init__(self, loop: SlamNavigator) -> None:
        self._loop = loop
        self._goal: FloatArray | None = None

    @property
    def loop(self) -> SlamNavigator:
        return self._loop

    @property
    def status(self) -> str:
        """``lost``, ``starting`` (nothing mapped yet), ``reached``, ``idle`` (no goal yet), or
        the navigator's ``following`` or ``no_path``."""
        loop = self._loop
        if loop.halted:
            return "lost"
        if not loop.ready:
            return "starting"
        if loop.reached:
            return "reached"
        if loop.navigator.goal is None:
            return "idle"
        return loop.navigator.status

    def set_goal(self, goal: FloatArray) -> None:
        self._goal = np.array(goal, dtype=np.float64)

    def step(self, wheel_travel: ArrayLike, readings: ArrayLike) -> Command:
        ready = self._loop.perceive(wheel_travel, readings)
        if self._goal is not None:
            self._loop.navigator.retarget(self._goal)
            self._goal = None
        return self._loop.command() if ready else STOP


class ExploreMode:
    """Frontier exploration: a :class:`SlamExplorer`, which sets its own goals."""

    def __init__(self, explorer: SlamExplorer) -> None:
        self._explorer = explorer

    @property
    def loop(self) -> SlamNavigator:
        return self._explorer.loop

    @property
    def explorer(self) -> FrontierExplorer:
        """The frontier explorer (read it)."""
        return self._explorer.explorer

    @property
    def status(self) -> str:
        """The explorer's: ``starting``, ``exploring``, ``complete``, ``timeout`` or ``lost``."""
        return self._explorer.status

    def set_goal(self, goal: FloatArray) -> None:
        raise ValueError("an exploring navigator sets its own goals")

    def step(self, wheel_travel: ArrayLike, readings: ArrayLike) -> Command:
        return self._explorer.step(wheel_travel, readings)


def build_mode(sensor: RangeSensor, params: NavigatorCoreParams) -> Mode:
    """The mode of ``params`` on a scan-matching SLAM front end for ``sensor``, with the tuned
    continuous settings for the robot's speeds and ``control_period``
    (:func:`~rl_navigation.planning.tuned_params`)."""
    navigator, follower = tuned_params(params.v_max, params.omega_max, params.control_period)
    odometry = WheelOdometry(wheel_base=params.wheel_base)
    if params.mode == "explore":
        settings = ExplorerParams()
        if not params.last_resort:
            settings = replace(settings, last_resort_area=None)
        explorer = SlamExplorer.build(
            sensor,
            odometry,
            params.start_pose,
            navigator,
            follower,
            params.arena_size,
            explorer=settings,
        )
        return ExploreMode(explorer)
    loop = SlamNavigator.build(
        sensor,
        odometry,
        params.start_pose,
        None,
        navigator,
        follower,
        params.arena_size,
        params=SlamNavigatorParams(goal_radius=params.goal_radius),
    )
    return NavigateMode(loop)


@dataclass(frozen=True)
class StepOutput:
    """What one stepped scan gives the node to publish.

    Attributes:
        stamp_ns: The scan's stamp, which every output carries.
        command: The velocity command.
        status: The core's status (:attr:`NavigatorCore.status`).
        pose: ``(3,)`` the SLAM estimate in the map frame.
        covariance: ``(3, 3)`` its covariance.
        map_to_odom: ``(3,)`` the ``map -> odom`` transform at the scan's stamp.
        path: ``(K, 2)`` the navigator's plan, or None.
        map_version: The planner's map version: the map changed when it did.
        too_close: The scan's readings closer than the laser measures (``-inf``).
    """

    stamp_ns: int
    command: Command
    status: str
    pose: FloatArray
    covariance: FloatArray
    map_to_odom: FloatArray
    path: FloatArray | None
    map_version: int
    too_close: int


class OdometryBuffer:
    """The odometry poses of the last ``window_ns``, looked up at a stamp."""

    def __init__(self, window_ns: int) -> None:
        self._window = window_ns
        self._entries: deque[Odom] = deque()

    @property
    def latest(self) -> Odom | None:
        return self._entries[-1] if self._entries else None

    def add(self, odom: Odom) -> bool:
        """Keep a pose newer than the latest; returns False (and keeps nothing) for an older one."""
        latest = self.latest
        if latest is not None and odom.stamp_ns <= latest.stamp_ns:
            return False
        self._entries.append(odom)
        while self._entries[0].stamp_ns < odom.stamp_ns - self._window:
            self._entries.popleft()
        return True

    def pose_at(self, stamp_ns: int) -> tuple[str, FloatArray | None]:
        """``("ok", pose)`` interpolated at ``stamp_ns``; ``("wait", None)`` for a stamp newer than
        the latest pose; ``("too_old", None)`` for one older than the oldest kept."""
        if not self._entries or stamp_ns > self._entries[-1].stamp_ns:
            return "wait", None
        if stamp_ns < self._entries[0].stamp_ns:
            return "too_old", None
        after = next(odom for odom in self._entries if odom.stamp_ns >= stamp_ns)
        if after.stamp_ns == stamp_ns:
            return "ok", np.array(after.pose, dtype=np.float64)
        before = max(
            (odom for odom in self._entries if odom.stamp_ns < stamp_ns), key=lambda o: o.stamp_ns
        )
        fraction = (stamp_ns - before.stamp_ns) / (after.stamp_ns - before.stamp_ns)
        return "ok", interpolate_pose(before.pose, after.pose, fraction)


LoopFactory = Callable[[RangeSensor, NavigatorCoreParams], Mode]


class NavigatorCore:
    """The navigator node's logic (see the module docstring).

    Args:
        params: The node's settings.
        loop_factory: Builds the mode from the first scan's sensor model; :func:`build_mode` by
            default.
    """

    def __init__(
        self, params: NavigatorCoreParams, loop_factory: LoopFactory | None = None
    ) -> None:
        self.params = params
        self._factory = build_mode if loop_factory is None else loop_factory
        self._mode: Mode | None = None
        self._geometry: tuple[int, float, float, float, float] | None = None
        self._odometry = OdometryBuffer(nanoseconds(params.odom_buffer))
        self._period_ns = nanoseconds(params.control_period)
        self._timeout_ns = nanoseconds(params.scan_timeout)
        # The longest this navigator's command stays in force after the last odometry: the jump
        # allowance's time is capped there (module docstring, "Stop wins").
        self._max_drive_s = params.scan_timeout + params.control_period
        self._pending: tuple[Scan, int] | None = None  # a scan waiting for its odometry
        self._goal: FloatArray | None = None  # a goal given before the mode was built
        self._last_stamp: int | None = None
        self._last_received: int | None = None
        self._last_odom: FloatArray | None = None  # the odometry pose of the last stepped scan
        self._received: deque[int] = deque(maxlen=_PERIOD_SAMPLES + 1)
        self._stale = False
        self._jumped = False
        self.dropped: Counter[str] = Counter()

    @property
    def status(self) -> str:
        """``lost`` after an odometry jump, ``stale`` while the watchdog holds the robot,
        ``starting`` before the first scan, else the mode's status."""
        if self._jumped:
            return "lost"
        if self._stale:
            return "stale"
        return "starting" if self._mode is None else self._mode.status

    @property
    def grid(self) -> OccupancyGrid | None:
        """The SLAM grid, for the map topic; None before the first scan."""
        return None if self._mode is None else self._mode.loop.slam.grid

    def on_goal(self, goal: Goal) -> str | None:
        """Take a goal; returns why it was refused, or None."""
        if self.params.mode == "explore":
            return "goal ignored: the navigator is exploring"
        if goal.frame_id != MAP_FRAME:
            return f"goal refused: frame {goal.frame_id!r}, not {MAP_FRAME!r}"
        width, height = self.params.arena_size
        if not (0.0 <= goal.x <= width and 0.0 <= goal.y <= height):
            return f"goal refused: ({goal.x}, {goal.y}) is outside the arena {width} x {height} m"
        position = np.array([goal.x, goal.y])
        if self._mode is None:
            self._goal = position
        else:
            self._mode.set_goal(position)
        return None

    def on_odometry(self, odom: Odom, now_ns: int) -> StepOutput | None:
        """Take an odometry pose; steps a scan that was waiting for it. A pose that is not finite
        is dropped (it would pass the jump check and reach SLAM's prediction)."""
        if not np.all(np.isfinite(odom.pose)):
            self.dropped["odometry_not_finite"] += 1
            return None
        latest = self._odometry.latest
        if not self._odometry.add(odom):
            self.dropped["odometry_out_of_order"] += 1
            return None
        if latest is not None:
            elapsed = (odom.stamp_ns - latest.stamp_ns) / NS_PER_SECOND
            moved = math.hypot(*(np.asarray(odom.pose)[:2] - np.asarray(latest.pose)[:2]))
            allowed = self.params.v_max * min(elapsed, self._max_drive_s)
            if moved > allowed + self.params.jump_margin:
                self._jumped = True
        return self._try_step(now_ns)

    def on_scan(self, scan: Scan, now_ns: int) -> StepOutput | None:
        """Take a scan; steps it once its odometry is in."""
        geometry = (
            len(scan.ranges),
            scan.angle_min,
            scan.angle_increment,
            scan.range_min,
            scan.range_max,
        )
        if self._mode is None:
            self._geometry = geometry
            self._mode = self._factory(sensor_from_scan(scan), self.params)
            if self._goal is not None:
                self._mode.set_goal(self._goal)
                self._goal = None
        elif geometry != self._geometry:
            self.dropped["geometry"] += 1
            return None
        newest = self._last_stamp if self._pending is None else self._pending[0].stamp_ns
        if newest is not None and scan.stamp_ns <= newest:
            self.dropped["out_of_order"] += 1
            return None
        if self._pending is not None:
            self.dropped["superseded"] += 1
        self._pending = (scan, now_ns)
        return self._try_step(now_ns)

    def on_tick(self, now_ns: int) -> Command | None:
        """The watchdog: zero before the first stepped scan and once ``scan_timeout`` has passed
        since the last one was received, else None (the last command stands)."""
        self._expire(now_ns)
        if self._last_received is None:
            return STOP
        if now_ns - self._last_received >= self._timeout_ns:
            self._stale = True
            return STOP
        return None

    def watchdog_deadline(self) -> int | None:
        """When :meth:`on_tick` next zeroes: the last stepped scan's receipt plus
        ``scan_timeout``, or None before the first one (every tick zeroes then)."""
        if self._last_received is None:
            return None
        return self._last_received + self._timeout_ns

    def period_warning(self) -> str | None:
        """A warning when the median interval between stepped scans is more than 20 % off
        ``control_period`` (the follower's ``dt``), else None."""
        if len(self._received) < 3:
            return None
        times = list(self._received)
        median = (
            statistics.median(b - a for a, b in zip(times, times[1:], strict=False)) / NS_PER_SECOND
        )
        if (
            abs(median - self.params.control_period)
            <= PERIOD_TOLERANCE * self.params.control_period
        ):
            return None
        return (
            f"scans arrive every {median:.2f} s, but control_period is "
            f"{self.params.control_period:.2f} s: set it to the scan period"
        )

    def _expire(self, now_ns: int) -> None:
        if self._pending is not None and now_ns - self._pending[1] > self._period_ns:
            self._pending = None
            self.dropped["no_odometry"] += 1

    def _try_step(self, now_ns: int) -> StepOutput | None:
        self._expire(now_ns)
        if self._pending is None:
            return None
        scan, received = self._pending
        found, odom_pose = self._odometry.pose_at(scan.stamp_ns)
        if found == "wait":
            return None
        self._pending = None
        if odom_pose is None:
            self.dropped["no_odometry"] += 1
            return None
        return self._step(scan, received, odom_pose)

    def _step(self, scan: Scan, received: int, odom_pose: FloatArray) -> StepOutput:
        mode = self._mode
        assert mode is not None  # a scan builds it before it can wait
        readings, too_close = readings_from_scan(scan)
        if self._last_odom is None:
            travel = np.zeros(2)
        else:
            travel = wheel_travel_from_odometry(self._last_odom, odom_pose, self.params.wheel_base)
        command = STOP if self._jumped else mode.step(travel, readings)
        self._last_odom = odom_pose
        self._last_stamp = scan.stamp_ns
        self._last_received = received
        self._received.append(received)
        self._stale = False
        loop = mode.loop
        path = loop.navigator.path
        return StepOutput(
            stamp_ns=scan.stamp_ns,
            command=command,
            status=self.status,
            pose=np.array(loop.pose, dtype=np.float64),
            covariance=np.array(loop.covariance, dtype=np.float64),
            map_to_odom=compose(loop.pose, invert(odom_pose)),
            path=None if path is None else np.array(path, dtype=np.float64),
            map_version=loop.world_map.version,
            too_close=too_close,
        )
