"""One comparison episode: a controller played from a seeded reset, and what it did.

:func:`play` resets the environment with ``seed`` (the layout comes from the environment's own
generator, so every controller sees the same layout for the same seed), steps it until it ends
or ``max_steps`` pass, and returns an :class:`EpisodeRecord`. An episode ends as the trainer's
evaluation ends one: on ``terminated`` (the goal or a collision), on ``truncated`` (the wrapper's
time limit) or after ``max_steps``; and when the controller halts (a SLAM row that is lost), at
once, without another step.

The truth is read here only to score: for a controller that estimates its own pose (a SLAM row),
each act's estimate is compared with the pose the scan it was given was taken at.
"""

import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from rl_navigation.gym_env import MAX_EPISODE_STEPS
from rl_navigation.planning import (
    FollowerParams,
    Navigator,
    NavigatorParams,
    TrueMap,
    polyline_length,
)
from rl_navigation.planning_comparison.controllers import RESOLUTION, Controller, navigation_env
from rl_navigation.sim import Layout, clearance
from rl_navigation.sim.kinematics import wrap_angle

#: Decimals the pose errors are kept to: a micrometre and a microradian.
_ERROR_DECIMALS = 6


@dataclass(frozen=True)
class EpisodeRecord:
    """What one episode did.

    Args:
        seed: The reset seed, which names the layout.
        success: Ended at the goal.
        collision: Ended in a collision.
        timeout: None of these: cut by the time limit.
        steps: Steps played.
        reward: The environment's reward, summed.
        time: Seconds driven (``steps * dt``).
        path_length: Metres driven by the robot's centre.
        shortest_length: The layout's shortest path in metres (:func:`shortest_length`), for SPL.
        min_clearance: The least distance in metres from the robot's centre to an obstacle or a
            wall, start and every step included.
        step_ms: Each step's control time in milliseconds, from the observation to the action,
            to the microsecond.
        ladder_level: The deepest margin-ladder level a plan used (0 full margin, 1 half, 2
            none), or None for a policy or a planner that found no path.
        halted: Ended because the controller halted (a SLAM row that lost its pose): neither a
            success nor a collision.
        position_error: For a controller that estimates its pose, each act's distance in metres
            from its estimate to the true position; empty for the others.
        heading_error: The same acts' absolute heading error in radians, wrapped to ``[0, pi]``.
    """

    seed: int
    success: bool
    collision: bool
    timeout: bool
    steps: int
    reward: float
    time: float
    path_length: float
    shortest_length: float
    min_clearance: float
    step_ms: tuple[float, ...]
    ladder_level: int | None
    halted: bool = False
    position_error: tuple[float, ...] = ()
    heading_error: tuple[float, ...] = ()

    @property
    def plan_ms_max(self) -> float:
        """The slowest control step in milliseconds."""
        return max(self.step_ms)


def shortest_length(layout: Layout, robot_radius: float, resolution: float = RESOLUTION) -> float:
    """The length of the layout's shortest collision-free path for the robot's centre, as the
    planner finds it on the true map with no margin (inflated by the radius and half a cell):
    A*, then shortcut smoothing. The start-to-goal distance when there is none, so a success
    still counts.

    Args:
        layout: The layout.
        robot_radius: The robot's radius in metres.
        resolution: The grid's cell size in metres.
    """
    params = NavigatorParams(robot_radius=robot_radius, margin=0.0)
    # Speeds only shape the follower, which is not stepped: the path is all that is read.
    navigator = Navigator(layout.goal, params, FollowerParams(1.0, 1.0, 0.1))
    navigator.command(layout.start, TrueMap(layout.arena, resolution))
    if navigator.path is None:
        return float(np.hypot(*(layout.goal - layout.start[:2])))
    return polyline_length(navigator.path)


def play(
    env: Any,
    controller: Controller,
    seed: int,
    *,
    max_steps: int = MAX_EPISODE_STEPS,
    shortest_cache: dict[int, float] | None = None,
) -> EpisodeRecord:
    """Play one episode of ``controller`` from ``env.reset(seed=seed)``, which the controller is
    reset with too (a SLAM row draws its encoder noise from it). After each act, a controller that
    has halted ends the episode before the environment is stepped again.

    Args:
        env: A :class:`~rl_navigation.gym_env.NavigationGymEnv` or a wrapper of one (any object
            with Gymnasium's ``reset`` and ``step`` over it).
        controller: What drives.
        seed: The reset seed.
        max_steps: Steps after which the episode is cut.
        shortest_cache: Shortest lengths by seed, shared by the rows that play the same layouts,
            so each is planned once; filled in here.

    Raises:
        TypeError: If ``env`` is not a navigation environment.
    """
    raw = navigation_env(env)
    observation, _ = env.reset(seed=seed)
    assert raw.world is not None and raw.layout is not None
    if shortest_cache is not None and seed in shortest_cache:
        shortest = shortest_cache[seed]
    else:
        shortest = shortest_length(raw.layout, raw.layout_params.robot_radius)
        if shortest_cache is not None:
            shortest_cache[seed] = shortest
    controller.reset(raw, seed=seed)
    positions = [raw.world.pose[:2].copy()]
    step_ms: list[float] = []
    position_error: list[float] = []
    heading_error: list[float] = []
    reward, steps, halted = 0.0, 0, False
    info: dict[str, Any] = {}
    while True:
        start = time.perf_counter()
        action = controller.act(observation)
        step_ms.append(round(1e3 * (time.perf_counter() - start), 3))
        estimate = controller.estimated_pose
        if estimate is not None:
            error = np.asarray(estimate, dtype=np.float64) - raw.world.pose
            position_error.append(round(float(np.hypot(*error[:2])), _ERROR_DECIMALS))
            heading_error.append(round(abs(float(wrap_angle(error[2]))), _ERROR_DECIMALS))
        if controller.halted:
            halted = True
            break
        observation, step_reward, terminated, truncated, info = env.step(action)
        reward += float(step_reward)
        steps += 1
        positions.append(raw.world.pose[:2].copy())
        if terminated or truncated or steps >= max_steps:
            break
    path = np.array(positions)
    # A halt at the first act leaves no step's info: a halted episode is neither outcome.
    success = not halted and bool(info["is_success"])
    collision = not halted and bool(info["collision"])
    return EpisodeRecord(
        seed=seed,
        success=success,
        collision=collision,
        timeout=not success and not collision and not halted,
        steps=steps,
        reward=reward,
        time=steps * raw.dt,
        path_length=polyline_length(path),
        shortest_length=shortest,
        min_clearance=float(clearance(raw.world.arena, path).min()),
        step_ms=tuple(step_ms),
        ladder_level=controller.ladder_level,
        halted=halted,
        position_error=tuple(position_error),
        heading_error=tuple(heading_error),
    )
