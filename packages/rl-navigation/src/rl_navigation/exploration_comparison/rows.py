"""The rows of the exploration comparison, and the desk doubles two of them drive through.

- ``E-slam``: :class:`~rl_navigation.autonomy.SlamExplorer` on the scan-matching front end, the
  system under test.
- ``E-truepose``: the same explorer, its grid mapped at the true pose by :class:`TruePoseSlam`
  (a :class:`~rl_navigation.autonomy.Slam` double): SLAM's cost, isolated.
- ``E-oracle``: the same frontier code on the true map's knowledge (:class:`OracleMap`): a cell
  is known once a noise-free ray from a visited true pose has reached it, with its true label,
  and the navigator plans on :class:`~rl_navigation.planning.TrueMap`. It runs without the
  explorer's last resort: an exact map has no half cell to give, and the robot's radius alone
  leaves no room for the follower's tracking error (2 of 200 tuning layouts collided).
- ``E-big``: ``E-slam`` on the 10 x 10 m arenas of ``SLAM-4``'s ``BIG_ARENA`` (reported only).
- ``E-edge``: ``E-slam`` on the hand-built arenas (:mod:`.arenas`, reported only).

Every row drives the robot's 360-beam lidar with continuous commands at the navigator's tuned
continuous settings, and reads encoders from the executed command with ``WheelOdometry`` noise.
None is an optimal tour (that is NP-hard): the references only bound what the explorer loses to
SLAM and to the map it builds.
"""

from dataclasses import dataclass, replace
from typing import Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray

from rl_navigation.autonomy import SlamExplorer, SlamNavigator
from rl_navigation.exploration_comparison.records import DT
from rl_navigation.mapping.beams import scan_endpoints
from rl_navigation.mapping.evaluation import true_maps
from rl_navigation.mapping.grid import LIDAR_LOG_ODDS, OccupancyGrid
from rl_navigation.planning import (
    PLANNING_RESOLUTION,
    Command,
    Navigator,
    PlanningGrid,
    TrueMap,
    tuned_params,
)
from rl_navigation.planning.explorer import (
    EXPLORING,
    STARTING,
    ExplorerParams,
    FrontierExplorer,
)
from rl_navigation.sim.geometry import Arena, FloatArray
from rl_navigation.sim.odometry import WheelOdometry
from rl_navigation.sim.sensors import RangeSensor
from rl_navigation.sim.world import World
from rl_navigation.slam.frames import arena_frame
from rl_navigation.slam.scan_matching import ScanMatchSettings, ScanMatchUpdate

#: The navigation environment's robot: ``v_max`` (m/s) and ``omega_max`` (rad/s); the control
#: period is :data:`~rl_navigation.exploration_comparison.records.DT`.
V_MAX, OMEGA_MAX = 0.5, 2.0
NAVIGATOR, FOLLOWER = tuned_params(V_MAX, OMEGA_MAX, DT)
_STOP = Command(0.0, 0.0)


@dataclass(frozen=True)
class ExplorerRow:
    """One row: who explores, and on which arenas.

    Args:
        name: The row's name.
        source: ``"slam"``, ``"truepose"`` or ``"oracle"`` (see the module docstring).
        family: ``"standard"`` (the 5 x 5 m layouts), ``"big"`` (10 x 10 m) or ``"edge"`` (the
            hand-built arenas, which ignore the seeds asked for).
        gated: Whether the row may carry gates; the others are reported only.
        description: One line for the report.
    """

    name: str
    source: str
    family: str
    gated: bool
    description: str
    robot_radius: float = NAVIGATOR.robot_radius


ROWS = {
    row.name: row
    for row in (
        ExplorerRow("E-slam", "slam", "standard", True, "SlamExplorer on scan-matching SLAM"),
        ExplorerRow("E-truepose", "truepose", "standard", True, "the explorer on the true pose"),
        ExplorerRow("E-oracle", "oracle", "standard", True, "the true map's frontiers"),
        ExplorerRow("E-big", "slam", "big", False, "E-slam on 10 x 10 m arenas"),
        ExplorerRow("E-edge", "slam", "edge", False, "E-slam on the hand-built arenas"),
    )
}


class TruePoseSlam:
    """A :class:`~rl_navigation.autonomy.Slam` double that maps every scan at the world's true pose,
    on the grid a :class:`~rl_navigation.slam.ScanMatchingSlam` would have (the arena grown by
    ``BOUNDS_MARGIN``). Desk only: it reads the simulator's state."""

    def __init__(
        self,
        world: World,
        sensor: RangeSensor,
        arena_size: tuple[float, float],
        settings: ScanMatchSettings,
    ) -> None:
        shape, origin = arena_frame(Arena(*arena_size), settings.resolution)
        self._world = world
        self._sensor = sensor
        self._grid = OccupancyGrid(sensor, shape, settings.resolution, settings.model, origin)

    @property
    def pose(self) -> FloatArray:
        return self._world.pose.copy()

    @property
    def covariance(self) -> FloatArray:
        return np.zeros((3, 3))

    @property
    def grid(self) -> OccupancyGrid:
        return self._grid

    def predict(self, wheel_travel: ArrayLike) -> None:
        """Nothing: the pose is the world's."""
        del wheel_travel

    def reanchor(self, pose: ArrayLike, covariance: ArrayLike) -> None:
        """Nothing: the pose is the world's."""
        del pose, covariance

    def update(self, readings: ArrayLike) -> ScanMatchUpdate:
        """Map the scan at the true pose; nothing is matched."""
        points, _ = scan_endpoints(self._sensor, readings)
        used = np.zeros(self._sensor.num_readings, dtype=bool)
        if len(points) == 0:
            return ScanMatchUpdate(used, None, False)
        self._grid.update(self._world.pose, readings)
        return ScanMatchUpdate(used, None, True)


class OracleMap:
    """The true map's knowledge, as a frontier map: the cells a noise-free ray has reached, labelled
    from the true arena (occupied within half a cell of an obstacle, ``true_maps``'s
    ``touching``), on the arena's frame; the configuration space is the true arena's."""

    def __init__(self, arena: Arena, sensor: RangeSensor, resolution: float) -> None:
        touching = true_maps(arena, resolution).touching
        self._labels = np.where(touching, 1.0, -1.0)
        self._grid = OccupancyGrid(sensor, touching.shape, resolution, LIDAR_LOG_ODDS)
        self._true = TrueMap(arena, resolution)
        self.resolution = float(resolution)

    @property
    def true_map(self) -> TrueMap:
        return self._true

    def update(self, pose: ArrayLike, true_ranges: ArrayLike) -> None:
        """Mark the cells the noise-free scan at the true ``pose`` reaches."""
        self._grid.update(pose, true_ranges)

    def window_state(self) -> tuple[FloatArray, NDArray[np.bool_]]:
        observed = self._grid.observed
        log_odds = np.where(observed, self._labels, 0.0)
        log_odds.setflags(write=False)
        return log_odds, observed

    def grid(self, inflation: float) -> PlanningGrid:
        return self._true.grid(inflation)


class Runner(Protocol):
    """One row's robot, as an episode drives it."""

    @property
    def status(self) -> str: ...

    @property
    def explorer(self) -> FrontierExplorer: ...

    @property
    def estimate(self) -> FloatArray: ...

    @property
    def lost(self) -> bool: ...

    @property
    def squeezing(self) -> bool: ...

    def window(self) -> tuple[FloatArray, NDArray[np.bool_]]:
        """``(log_odds, observed)``: the map the episode scores, on the arena's frame, in its own
        cells (the SLAM grid's, not the planner's view of it)."""
        ...

    def step(
        self, wheel_travel: ArrayLike, readings: ArrayLike, true_ranges: ArrayLike
    ) -> Command: ...


class _SlamRunner:
    def __init__(self, explorer: SlamExplorer) -> None:
        self._explorer = explorer

    @property
    def status(self) -> str:
        return self._explorer.status

    @property
    def explorer(self) -> FrontierExplorer:
        return self._explorer.explorer

    @property
    def estimate(self) -> FloatArray:
        return self._explorer.loop.pose

    @property
    def lost(self) -> bool:
        return self._explorer.loop.halted

    @property
    def squeezing(self) -> bool:
        return self._explorer.loop.navigator.squeezing

    def window(self) -> tuple[FloatArray, NDArray[np.bool_]]:
        return self._explorer.loop.world_map.grid_window_state()

    def step(self, wheel_travel: ArrayLike, readings: ArrayLike, true_ranges: ArrayLike) -> Command:
        del true_ranges
        return self._explorer.step(wheel_travel, readings)


class _OracleRunner:
    def __init__(self, world: World, sensor: RangeSensor, params: ExplorerParams) -> None:
        self._world = world
        self._map = OracleMap(world.arena, sensor, PLANNING_RESOLUTION)
        self._navigator = Navigator(None, NAVIGATOR, FOLLOWER)
        self._navigator.prepare(self._map.true_map)
        self._explorer = FrontierExplorer(replace(params, last_resort_area=None), FOLLOWER)

    @property
    def status(self) -> str:
        return self._explorer.status

    @property
    def explorer(self) -> FrontierExplorer:
        return self._explorer

    @property
    def estimate(self) -> FloatArray:
        return self._world.pose

    @property
    def lost(self) -> bool:
        return False

    @property
    def squeezing(self) -> bool:
        return self._navigator.squeezing

    def window(self) -> tuple[FloatArray, NDArray[np.bool_]]:
        return self._map.window_state()

    def step(self, wheel_travel: ArrayLike, readings: ArrayLike, true_ranges: ArrayLike) -> Command:
        del wheel_travel, readings
        if self._explorer.status not in (STARTING, EXPLORING):
            return _STOP
        pose = self._world.pose
        self._map.update(pose, true_ranges)
        self._explorer.step(self._map, pose, self._navigator)
        return self._navigator.command(pose, self._map.true_map)


def make_runner(
    row: ExplorerRow,
    world: World,
    sensor: RangeSensor,
    odometry: WheelOdometry,
    params: ExplorerParams,
) -> Runner:
    """``row``'s robot at the world's start pose (the map frame), on the world's arena."""
    if row.source == "oracle":
        return _OracleRunner(world, sensor, params)
    size = (world.arena.width, world.arena.height)
    if row.source == "truepose":
        slam = TruePoseSlam(world, sensor, size, ScanMatchSettings())
        loop = SlamNavigator(slam, None, NAVIGATOR, FOLLOWER, planning_box=(0.0, 0.0, *size))
        return _SlamRunner(SlamExplorer(loop, params))
    return _SlamRunner(
        SlamExplorer.build(sensor, odometry, world.pose, NAVIGATOR, FOLLOWER, size, explorer=params)
    )
