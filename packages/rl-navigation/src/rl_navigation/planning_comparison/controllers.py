"""What drives the robot in a comparison episode: a trained policy, or the planner on a map.

A controller is reset with the raw :class:`~rl_navigation.gym_env.NavigationGymEnv` of each
episode and its reset seed, then gives one action per observation. :class:`PolicyController` hands the observation
to a :class:`Policy` (any object with ``select_action(observation, training=False)``, such as an
``rl_core`` agent, which this module never imports). :class:`PlannerController` runs a
:class:`~rl_navigation.planning.Navigator` on the true map (an oracle: it sees every obstacle) or
on an online log-odds map built from the readings already in the observation; both read the
robot's true pose, as the policies read the goal from it. The ``S`` rows'
:class:`~rl_navigation.planning_comparison.slam_controller.SlamController` reads no truth after its
reset: it steers on SLAM's own pose and map.

A planner row plays one sensor of :data:`SENSOR_PRESETS`, the one table that names both the
environment settings its rows play and its online map's log-odds model: the ``P`` rows the five
HC-SR04 sonars the policies were trained with, the ``L`` rows the robot's 360-beam lidar. A
preset's settings are laid over the planner config's environment, so the ``hc_sr04`` preset
forces ``sensor: hc_sr04`` even on a config that names the lidar (before the presets, a P row
played whatever sensor its config named).
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, NamedTuple, Protocol

import numpy as np
from numpy.typing import NDArray

from rl_navigation.gym_env import (
    DISCRETE_ACTIONS,
    GOAL_AND_COMMAND,
    NavigationGymEnv,
    make_sensor,
)
from rl_navigation.mapping import HC_SR04_LOG_ODDS, LIDAR_LOG_ODDS, LogOddsModel, OccupancyGrid
from rl_navigation.planning import (
    DEFAULT_MAP_RANGE,
    TUNED_SETTINGS,
    FollowerParams,
    Navigator,
    NavigatorParams,
    OnlineMap,
    PlanningMap,
    TrueMap,
    continuous_action,
    safe_discrete_action,
)
from rl_navigation.sim import ROBOT_LIDAR_BEAMS, RangeSensor

#: The planning grid's cell size in metres.
RESOLUTION = 0.05

MAP_SOURCES = ("true", "online")


@dataclass(frozen=True)
class SensorPreset:
    """A sensor the planner rows play: the environment settings that give it (config names,
    applied over the config's ``environment`` section) and the online map's log-odds model."""

    env: Mapping[str, Any]
    log_odds: LogOddsModel

    def sensor(self) -> RangeSensor:
        """The range sensor these settings give the environment."""
        return make_sensor(self.env["sensor"], self.env.get("lidar_beams", 64))

    def describe(self) -> str:
        """The settings as a header names them, e.g. ``sensor lidar, lidar_beams 360``."""
        return ", ".join(f"{key} {value}" for key, value in self.env.items())


#: Each sensor a planner row may play, by name.
SENSOR_PRESETS = {
    "hc_sr04": SensorPreset({"sensor": "hc_sr04"}, HC_SR04_LOG_ODDS),
    "lidar360": SensorPreset({"sensor": "lidar", "lidar_beams": ROBOT_LIDAR_BEAMS}, LIDAR_LOG_ODDS),
}

#: The sensor of the trained policies, and of the planner rows they are paired with.
POLICY_SENSOR = "hc_sr04"


class PlannerRow(NamedTuple):
    """A planner row: its map source, which alone names its controller (``"true"`` and
    ``"online"`` a :class:`PlannerController`, ``"slam"`` a ``SlamController``:
    :data:`CONTROLLER_FACTORIES`), action kind, sensor (a :data:`SENSOR_PRESETS` name), family
    (the prefix of its name, which names its gates) and the start a SLAM row's estimate is given:
    ``"true"``, the layout's start pose, or ``"noisy"``, that pose plus ``SLAM-4``'s start error.
    """

    map_source: str
    actions: str
    sensor: str
    family: str
    start: str = "true"

    @property
    def gated(self) -> bool:
        """Whether its family's gates judge it: a row from a noisy start is reported only (the
        maintainer's decision for the SLAM rows), so no gate names it and its family's solo
        timing run need not play it."""
        return self.start == "true"

    def make_controller(self) -> "Controller":
        """A new controller for this row, from :data:`CONTROLLER_FACTORIES`."""
        return CONTROLLER_FACTORIES[self.map_source](self)


#: Each planner row by name.
PLANNER_ROWS = {
    "P-true-c": PlannerRow("true", "continuous", "hc_sr04", "P"),
    "P-true-d": PlannerRow("true", "discrete", "hc_sr04", "P"),
    "P-online-c": PlannerRow("online", "continuous", "hc_sr04", "P"),
    "P-online-d": PlannerRow("online", "discrete", "hc_sr04", "P"),
    "L-true-c": PlannerRow("true", "continuous", "lidar360", "L"),
    "L-true-d": PlannerRow("true", "discrete", "lidar360", "L"),
    "L-online-c": PlannerRow("online", "continuous", "lidar360", "L"),
    "L-online-d": PlannerRow("online", "discrete", "lidar360", "L"),
    "S-slam-c": PlannerRow("slam", "continuous", "lidar360", "S"),
    "S-slam-d": PlannerRow("slam", "discrete", "lidar360", "S"),
    "S-slam-c-noisy": PlannerRow("slam", "continuous", "lidar360", "S", start="noisy"),
}


def planner_family(name: str) -> str | None:
    """The family of the planner row ``name``, or None for a name that is not one."""
    row = PLANNER_ROWS.get(name)
    return None if row is None else row.family


class Policy(Protocol):
    """Anything that picks an action from an observation, greedily when ``training`` is False."""

    def select_action(self, observation: NDArray[Any], training: bool = False) -> Any: ...


class Controller(Protocol):
    """One action per observation, reset at the start of every episode with its reset seed.

    ``estimated_pose`` is the pose the controller steers from when it estimates its own (else
    None), and ``halted`` whether it has stopped for good: the episode then ends."""

    def reset(self, env: NavigationGymEnv, *, seed: int | None = None) -> None: ...

    def act(self, observation: Any) -> Any: ...

    @property
    def ladder_level(self) -> int | None: ...

    @property
    def estimated_pose(self) -> NDArray[np.float64] | None: ...

    @property
    def halted(self) -> bool: ...


class MarginLadder:
    """The deepest margin-ladder level an episode's plans used: 0 at the full margin, 1 at half,
    2 at none; None while no plan was found."""

    def __init__(self, params: NavigatorParams, resolution: float) -> None:
        self._inflations = params.inflations(resolution)
        self.deepest: int | None = None

    def note(self, navigator: Navigator) -> None:
        """Take the inflation of ``navigator``'s current plan."""
        if navigator.inflation is not None:
            level = self._inflations.index(navigator.inflation)
            self.deepest = level if self.deepest is None else max(self.deepest, level)


def navigation_settings(env: NavigationGymEnv) -> tuple[NavigatorParams, FollowerParams]:
    """The navigator's and the follower's settings on ``env``: its robot radius, ``v_max``,
    ``omega_max`` and ``dt``, and its action kind's :data:`~rl_navigation.planning.TUNED_SETTINGS`."""
    settings = TUNED_SETTINGS["continuous" if env.continuous else "discrete"]
    params = NavigatorParams(robot_radius=env.layout_params.robot_radius, margin=settings.margin)
    follower = FollowerParams(
        env.v_max, env.omega_max, env.dt, turn_in_place=settings.turn_in_place
    )
    return params, follower


def navigation_env(env: Any) -> NavigationGymEnv:
    """The raw navigation environment under ``env``: itself, its ``unwrapped`` (Gymnasium
    wrappers), or its ``env.unwrapped`` (the framework's wrapper).

    Raises:
        TypeError: If there is none.
    """
    for candidate in (
        env,
        getattr(env, "unwrapped", None),
        getattr(getattr(env, "env", None), "unwrapped", None),
    ):
        if isinstance(candidate, NavigationGymEnv):
            return candidate
    raise TypeError(f"expected a NavigationGymEnv or a wrapper of one, got {type(env).__name__}")


class PolicyController:
    """Plays ``policy`` greedily."""

    def __init__(self, policy: Policy) -> None:
        self.policy = policy

    def reset(self, env: NavigationGymEnv, *, seed: int | None = None) -> None:
        """Nothing to reset: the policy keeps no episode state here."""

    def act(self, observation: Any) -> Any:
        return self.policy.select_action(observation, training=False)

    @property
    def ladder_level(self) -> int | None:
        """None: a policy has no margin ladder."""
        return None

    @property
    def estimated_pose(self) -> None:
        """None: a policy estimates no pose."""
        return None

    @property
    def halted(self) -> bool:
        """False: a policy never halts."""
        return False


class PlannerController:
    """Plans and follows with a :class:`~rl_navigation.planning.Navigator`.

    At each reset it builds a navigator for the episode's goal with the environment's ``v_max``,
    ``omega_max``, ``dt`` and robot radius and the action kind's
    :data:`~rl_navigation.planning.TUNED_SETTINGS`, and a
    map: the episode's arena (``"true"``, prepared at every ladder level before the first step)
    or an empty HC-SR04 log-odds grid (``"online"``) that each step updates from the
    observation's readings (``observation[GOAL_AND_COMMAND:] * max_range``), so no scan is read
    beyond the one the policy would see. A step reads the true pose, updates the online map,
    asks for a command and maps it to an action: :func:`~rl_navigation.planning.continuous_action`,
    or :func:`~rl_navigation.planning.safe_discrete_action` on the navigator's safety grid.

    Args:
        map_source: ``"true"`` or ``"online"``.
        sensor: The :data:`SENSOR_PRESETS` name of the sensor the environment must have; it
            gives the online map its log-odds model.
        resolution: The grid's cell size in metres.
        map_range: The online map's farthest reading that marks a hit, in metres (farther ones
            only clear).

    Raises:
        ValueError: An unknown map source or sensor; at reset, an environment whose sensor is
            not the preset's.
    """

    def __init__(
        self,
        map_source: str,
        sensor: str = "hc_sr04",
        resolution: float = RESOLUTION,
        map_range: float = DEFAULT_MAP_RANGE,
    ) -> None:
        if map_source not in MAP_SOURCES:
            raise ValueError(
                f"map_source must be one of {', '.join(MAP_SOURCES)}, got {map_source!r}"
            )
        if sensor not in SENSOR_PRESETS:
            raise ValueError(f"sensor must be one of {', '.join(SENSOR_PRESETS)}, got {sensor!r}")
        self.map_source = map_source
        self.sensor = sensor
        self.resolution = resolution
        self.map_range = map_range
        self._env: NavigationGymEnv | None = None
        self._map: PlanningMap | None = None
        self._navigator: Navigator | None = None
        self._ladder: MarginLadder | None = None

    @property
    def navigator(self) -> Navigator:
        """This episode's navigator.

        Raises:
            RuntimeError: Before the first reset.
        """
        if self._navigator is None:
            raise RuntimeError("PlannerController.reset has not been called")
        return self._navigator

    @property
    def world_map(self) -> PlanningMap:
        """This episode's map.

        Raises:
            RuntimeError: Before the first reset.
        """
        if self._map is None:
            raise RuntimeError("PlannerController.reset has not been called")
        return self._map

    @property
    def ladder_level(self) -> int | None:
        """The deepest margin-ladder level a plan of this episode used: 0 at the full margin, 1 at
        half, 2 at none; None when no plan was found."""
        return None if self._ladder is None else self._ladder.deepest

    @property
    def estimated_pose(self) -> None:
        """None: it reads the true pose."""
        return None

    @property
    def halted(self) -> bool:
        """False: it never halts."""
        return False

    def reset(self, env: NavigationGymEnv, *, seed: int | None = None) -> None:
        """Build this episode's map and navigator; ``seed`` is not used (nothing is drawn)."""
        if env.layout is None:
            raise RuntimeError("reset the environment before the controller")
        preset = SENSOR_PRESETS[self.sensor]
        if not same_sensor(env.sensor, preset.sensor()):
            raise ValueError(
                f"this planner plays the {self.sensor} sensor ({preset.describe()}), and the "
                f"environment's has {env.sensor.num_readings} readings"
            )
        params, follower = navigation_settings(env)
        world_map: PlanningMap
        if self.map_source == "true":
            world_map = TrueMap(env.layout.arena, self.resolution)
        else:
            shape = (
                round(env.layout_params.height / self.resolution),
                round(env.layout_params.width / self.resolution),
            )
            grid = OccupancyGrid(env.sensor, shape, self.resolution, preset.log_odds)
            world_map = OnlineMap(grid, self.map_range)
        self._env, self._map = env, world_map
        self._navigator = Navigator(env.layout.goal, params, follower)
        self._navigator.prepare(world_map)
        self._ladder = MarginLadder(params, self.resolution)

    def act(self, observation: Any) -> Any:
        env, world_map, navigator = self._env, self._map, self.navigator
        assert env is not None and env.world is not None and world_map is not None
        pose = env.world.pose
        if isinstance(world_map, OnlineMap):
            obs = np.asarray(observation, dtype=np.float64)
            if obs.shape != env.observation_space.shape:
                raise ValueError(
                    f"the online map reads the raw observation {env.observation_space.shape}, got "
                    f"{obs.shape}: play it without frame stacking or other observation settings"
                )
            world_map.update(pose, obs[GOAL_AND_COMMAND:] * env.sensor.max_range)
        command = navigator.command(pose, world_map)
        assert self._ladder is not None
        self._ladder.note(navigator)
        if env.continuous:
            return continuous_action(command, env.v_max, env.omega_max)
        grid = navigator.safety_grid(world_map)
        return safe_discrete_action(
            command, DISCRETE_ACTIONS, env.v_max, env.omega_max, pose, grid, env.dt
        )


def _slam_controller(row: PlannerRow) -> Controller:
    # Imported here: slam_controller imports this module.
    from rl_navigation.planning_comparison.slam_controller import SlamController

    return SlamController(row.sensor, noisy_start=row.start == "noisy")


#: The controller of each map source, built from its row (:meth:`PlannerRow.make_controller`).
CONTROLLER_FACTORIES: dict[str, Callable[[PlannerRow], Controller]] = {
    "true": lambda row: PlannerController("true", sensor=row.sensor),
    "online": lambda row: PlannerController("online", sensor=row.sensor),
    "slam": _slam_controller,
}


def same_sensor(a: RangeSensor, b: RangeSensor) -> bool:
    """The same mounts and cones; noise and dropout may differ (the sweeps change them)."""
    return (
        a.num_readings == b.num_readings
        and np.allclose(a.mount_angles, b.mount_angles)
        and (a.cone_width, a.rays_per_cone) == (b.cone_width, b.rays_per_cone)
    )
