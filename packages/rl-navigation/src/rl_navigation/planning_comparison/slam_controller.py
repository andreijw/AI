"""The ``S`` rows' controller: the robot-side loop on SLAM's own pose and map, fed from the
observation alone.

:class:`SlamController` drives an :class:`~rl_navigation.autonomy.SlamNavigator`. At reset it
copies the mission and the robot's configuration from the environment: the goal and the start
pose (the map frame: SLAM starts there), ``v_max``, ``omega_max``, ``dt``, the action kind, the
robot's radius and the arena's size (configuration, from ``layout_params``). Its model of the lidar
is :data:`~rl_navigation.planning_comparison.controllers.SENSOR_PRESETS`' sensor, not the
simulator's object; the environment's must have the same mounts. It keeps no reference to the
environment. Each act reads only the observation:

- the scan, ``observation[GOAL_AND_COMMAND:] * max_range``;
- the executed command, ``observation[3:5] * (v_max, omega_max)``, which the environment reports
  as what the wheels did, turned into an encoder reading by
  :meth:`~rl_navigation.sim.WheelOdometry.read` with its default noise (the model ``SLAM-4`` was
  judged with), drawn from the episode's own stream ``SeedSequence([seed, ENCODER_STREAM])``.

It never reads ``observation[0:3]``, the goal's distance and bearing, which the environment
computes from the true pose.

**The encoders, honestly.** They read the executed command, so they measure exactly what the
wheels did, slip included: the simulator's ``wheel_slip`` scales the command itself (the planner
configs have none). Ground slip the wheels do not feel is not modelled. The command passes through
the float32 observation (a relative error near 6e-8, far below the encoder noise). On a collision
they report the commanded motion while the robot stays put, but the episode ends there. The
framework wrapper's ``obs_noise_std`` would add noise to the command slots too, which no encoder
has, so a SLAM row must be played without it (``compare_planner.py`` refuses it).

**A noisy start** (``S-slam-c-noisy``). SLAM's map frame is the frame of the start pose it is
given. Given the true start plus ``SLAM-4``'s start error, the robot believes it stands at that
pose, so the mission is handed over in the same frame, as a robot told "you are here, the goal is
there" would hold it: the goal becomes ``s' + R(dtheta) (goal - s)`` (``s`` the true start,
``s'`` the given one) and the planner's window is the smallest box of whole cells holding the
arena rotated into that frame (axis-aligned, so its edges lie a little outside the rotated walls;
the walls themselves are mapped from the scans). SLAM's estimate is scored after the known start
transform is removed (:attr:`SlamController.estimated_pose`), so the error is SLAM's own drift,
not the start error carried along. The exact transform is used rather than a fitted alignment
(``align_se2``, as ``SLAM-4`` scores a trajectory): it is the frame SLAM was told, and a fit would
also absorb part of the drift the score is meant to measure.

**Commands to actions.** A command becomes :func:`~rl_navigation.planning.continuous_action`, or
:func:`~rl_navigation.planning.safe_discrete_action` on the navigator's safety grid at the
estimated pose. While the loop is not ready or once it has halted, its zero command is mapped
here: ``v = 0`` and ``omega = 0`` for the continuous actions; for the discrete ones, which have
no stop row, the first row with ``v = 0`` (a spin on the spot, which cannot collide), never the
nearest row to ``(0, 0)``, a tie that goes to straight ahead. :func:`~.episodes.play` ends the
episode when the loop halts.
"""

import dataclasses
from typing import Any

import numpy as np

from rl_navigation.autonomy import START_COVARIANCE, SlamNavigator, SlamNavigatorParams
from rl_navigation.gym_env import DISCRETE_ACTIONS, GOAL_AND_COMMAND, NavigationGymEnv
from rl_navigation.planning import (
    Command,
    continuous_action,
    planning_resolution_for,
    safe_discrete_action,
)
from rl_navigation.planning_comparison.controllers import (
    SENSOR_PRESETS,
    MarginLadder,
    navigation_settings,
    same_sensor,
)
from rl_navigation.sim import WheelOdometry
from rl_navigation.sim.geometry import FloatArray
from rl_navigation.sim.kinematics import wrap_angle
from rl_navigation.sim.streams import ENCODER_STREAM
from rl_navigation.slam import ScanMatchSettings

#: The second word of the noisy start's ``SeedSequence([seed, START_STREAM])``.
START_STREAM = 0x5747

#: The discrete action of the zero command: the first row that does not translate.
SPIN_ACTION = next(i for i, (v, _) in enumerate(DISCRETE_ACTIONS) if v == 0)

#: The command slots of the observation, ``(v / v_max, omega / omega_max)`` as executed.
_COMMAND = slice(GOAL_AND_COMMAND - 2, GOAL_AND_COMMAND)


class StartFrame:
    """The frame SLAM is given at a noisy start ``given`` for a robot truly at ``start``: the
    rigid transform that carries ``start`` onto ``given``, ``p -> given + R(dtheta) (p - start)``
    with ``dtheta = given_theta - start_theta``. The mission goes into it (the goal, the arena's
    box) and SLAM's estimate comes back out of it (to be scored against the truth)."""

    def __init__(self, start: FloatArray, given: FloatArray) -> None:
        self.start = np.array(start, dtype=np.float64)
        self.given = np.array(given, dtype=np.float64)
        turn = float(self.given[2] - self.start[2])
        self.turn = turn
        self.rotation = np.array(
            [[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]], dtype=np.float64
        )

    def to_given(self, points: Any) -> FloatArray:
        """``(N, 2)`` world points in the given frame."""
        world = np.atleast_2d(np.asarray(points, dtype=np.float64))
        result: FloatArray = self.given[:2] + (world - self.start[:2]) @ self.rotation.T
        return result

    def pose_to_world(self, pose: FloatArray) -> FloatArray:
        """``(3,)`` a pose of the given frame in the world frame."""
        xy = self.start[:2] + (pose[:2] - self.given[:2]) @ self.rotation
        return np.array([xy[0], xy[1], float(wrap_angle(pose[2] - self.turn))])

    def box(
        self, width: float, height: float, resolution: float
    ) -> tuple[float, float, float, float]:
        """The smallest box of whole cells (of a grid whose lines fall on multiples of
        ``resolution``) holding the ``width`` by ``height`` arena's corners in the given frame:
        an axis-aligned window over the rotated arena, so its edges lie up to about
        ``dtheta`` times the arena's size plus a cell outside the arena's walls."""
        corners = self.to_given([[0.0, 0.0], [width, 0.0], [0.0, height], [width, height]])
        low = np.floor(corners.min(axis=0) / resolution + 1e-9) * resolution
        high = np.ceil(corners.max(axis=0) / resolution - 1e-9) * resolution
        return (float(low[0]), float(low[1]), float(high[0]), float(high[1]))


class SlamController:
    """Steers with an :class:`~rl_navigation.autonomy.SlamNavigator` on SLAM's own estimate (see
    the module docstring).

    Args:
        sensor: The :data:`SENSOR_PRESETS` name of the lidar the environment must have.
        noisy_start: Give SLAM the true start plus ``N(0, START_COVARIANCE)``, ``SLAM-4``'s and
            ``FMAP-1``'s start error, drawn from ``SeedSequence([seed, START_STREAM])``, instead of
            the true start, and the mission in the frame that start defines (:class:`StartFrame`).
        settings: The scan matcher's settings; None uses the defaults.
        params: The loop's settings; None uses the defaults.
        odometry: The encoders, both the simulated ones and SLAM's model of them; None uses the
            defaults.

    Raises:
        ValueError: An unknown sensor or one that is not a lidar; at reset, no seed, or an
            environment whose sensor is not the preset's.
    """

    def __init__(
        self,
        sensor: str = "lidar360",
        *,
        noisy_start: bool = False,
        settings: ScanMatchSettings | None = None,
        params: SlamNavigatorParams | None = None,
        odometry: WheelOdometry | None = None,
    ) -> None:
        if sensor not in SENSOR_PRESETS:
            raise ValueError(f"sensor must be one of {', '.join(SENSOR_PRESETS)}, got {sensor!r}")
        if SENSOR_PRESETS[sensor].env["sensor"] != "lidar":
            raise ValueError(f"SLAM matches lidar scans: {sensor} is not a lidar")
        self.sensor = sensor
        self.noisy_start = noisy_start
        self.settings = ScanMatchSettings() if settings is None else settings
        self.params = SlamNavigatorParams() if params is None else params
        self.odometry = WheelOdometry() if odometry is None else odometry
        self._model = SENSOR_PRESETS[sensor].sensor()
        self._loop: SlamNavigator | None = None
        self._ladder: MarginLadder | None = None
        self._frame: StartFrame | None = None
        self._rng = np.random.default_rng()
        self._kinematics = (1.0, 1.0, 0.1)
        self._continuous = True

    def describe(self) -> str:
        """The settings as the report's header names them."""
        scan = ", ".join(
            f"{f.name} {getattr(self.settings, f.name)}" for f in dataclasses.fields(self.settings)
        )
        return (
            f"scan matching {scan}; lost after {self.params.lost_after} updates without an "
            "accepted match; replan after a pose jump over lookahead + v_max dt; encoders "
            f"wheel_base {self.odometry.wheel_base:g} m, noise k {self.odometry.noise_per_metre:.1e} m"
        )

    @property
    def slam_navigator(self) -> SlamNavigator:
        """This episode's loop.

        Raises:
            RuntimeError: Before the first reset.
        """
        if self._loop is None:
            raise RuntimeError("SlamController.reset has not been called")
        return self._loop

    @property
    def estimated_pose(self) -> FloatArray:
        """``(3,)`` the loop's estimate in the world frame: the pose it steers from, brought back
        through the known start transform after a noisy start (see :class:`StartFrame`)."""
        pose = self.slam_navigator.pose
        return pose if self._frame is None else self._frame.pose_to_world(pose)

    @property
    def halted(self) -> bool:
        """Whether the loop is lost and has halted for good."""
        return self.slam_navigator.halted

    @property
    def ladder_level(self) -> int | None:
        """The deepest margin-ladder level a plan of this episode used, as for the planner."""
        return None if self._ladder is None else self._ladder.deepest

    def reset(self, env: NavigationGymEnv, *, seed: int | None = None) -> None:
        """Build this episode's loop from the environment's mission and configuration.

        Raises:
            ValueError: No ``seed`` (the encoder noise is drawn from it), or an environment whose
                lidar is not the preset's.
            RuntimeError: An environment that has not been reset.
        """
        if seed is None:
            raise ValueError(
                "SlamController draws its encoder noise from the episode's seed: reset it with one"
            )
        if env.layout is None:
            raise RuntimeError("reset the environment before the controller")
        if (
            not same_sensor(env.sensor, self._model)
            or env.sensor.max_range != self._model.max_range
        ):
            raise ValueError(
                f"this controller plays the {self.sensor} sensor "
                f"({SENSOR_PRESETS[self.sensor].describe()}), and the environment's has "
                f"{env.sensor.num_readings} readings"
            )
        params, follower = navigation_settings(env)
        start = np.array(env.layout.start, dtype=np.float64)
        goal = np.array(env.layout.goal, dtype=np.float64)
        width, height = env.layout_params.width, env.layout_params.height
        box: tuple[float, float, float, float] | None = None
        self._frame = None
        if self.noisy_start:
            rng = np.random.default_rng(np.random.SeedSequence([seed, START_STREAM]))
            given = start + np.sqrt(np.diag(START_COVARIANCE)) * rng.standard_normal(3)
            given[2] = wrap_angle(given[2])
            self._frame = StartFrame(start, given)
            start, goal = given, self._frame.to_given(goal)[0]
            # On the planner's cell lines: a 2.5 cm grid's box must be whole 5 cm cells.
            box = self._frame.box(width, height, planning_resolution_for(self.settings.resolution))
        self._loop = SlamNavigator.build(
            self._model,
            self.odometry,
            start,
            goal,
            params,
            follower,
            (width, height),
            settings=self.settings,
            params=self.params,
            planning_box=box,
        )
        self._ladder = MarginLadder(params, self._loop.world_map.resolution)
        self._rng = np.random.default_rng(np.random.SeedSequence([seed, ENCODER_STREAM]))
        self._kinematics = (env.v_max, env.omega_max, env.dt)
        self._continuous = env.continuous

    def act(self, observation: Any) -> Any:
        loop, ladder = self.slam_navigator, self._ladder
        assert ladder is not None
        obs = np.asarray(observation, dtype=np.float64)
        if obs.shape != (GOAL_AND_COMMAND + self._model.num_readings,):
            raise ValueError(
                f"SLAM reads the raw observation ({GOAL_AND_COMMAND + self._model.num_readings},), "
                f"got {obs.shape}: play it without frame stacking or other observation settings"
            )
        v_max, omega_max, dt = self._kinematics
        v, omega = obs[_COMMAND] * (v_max, omega_max)
        travel = self.odometry.read(float(v), float(omega), dt, self._rng)
        command = loop.step(travel, obs[GOAL_AND_COMMAND:] * self._model.max_range)
        ladder.note(loop.navigator)
        if loop.halted or not loop.ready:
            command = Command(0.0, 0.0)
            return continuous_action(command, v_max, omega_max) if self._continuous else SPIN_ACTION
        if self._continuous:
            return continuous_action(command, v_max, omega_max)
        grid = loop.navigator.safety_grid(loop.world_map)
        return safe_discrete_action(
            command, DISCRETE_ACTIONS, v_max, omega_max, loop.pose, grid, dt
        )
