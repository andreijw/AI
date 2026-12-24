"""Saved maps for the localize tests (``tests/test_map_navigator.py``, ``tests/test_runtime_localize.py``):
a tuning layout of the navigation simulator, a ``SlamExplorer`` pass over it, and a second session's
world and encoders on noise independent of the first's."""

import math

import numpy as np

from rl_navigation.autonomy import SlamExplorer
from rl_navigation.mapping.saved_map import SavedMap
from rl_navigation.planning.explorer import COMPLETE, EXPLORING, STARTING
from rl_navigation.sim import WheelOdometry, World
from rl_navigation.sim.layouts import LayoutParams, generate_layout
from rl_navigation.sim.streams import LAYOUT_STREAM, episode_rngs

DT = 0.1
MAP_SEED, OTHER_SEED = 10003, 10004  # two of the exploration comparison's tuning layouts
SESSION_TWO = 20000  # offset of the second session's noise seeds: independent of the first's


def layout(seed):
    rng = np.random.default_rng(np.random.SeedSequence([seed, LAYOUT_STREAM]))
    return generate_layout(rng, LayoutParams())


def explored_map(seed, sensor, navigator, follower):
    """``SlamExplorer``'s map of layout ``seed``, explored to completion."""
    room = layout(seed)
    world_rng, encoder_rng = episode_rngs(seed)
    world = World(room.arena, sensor, room.start, room.goal, dt=DT)
    odometry = WheelOdometry()
    size = (room.arena.width, room.arena.height)
    explorer = SlamExplorer.build(sensor, odometry, world.pose, navigator, follower, size)
    travel = np.zeros(2)
    for _ in range(600):
        readings, _ = world.read_sensors(world_rng)
        command = explorer.step(travel, readings)
        if explorer.status not in (STARTING, EXPLORING):
            break
        motion = world.step(command.v, command.omega, world_rng)
        travel = odometry.read(motion.v, motion.omega, DT, encoder_rng)
    assert explorer.status == COMPLETE
    return explorer.loop.saved_map()


class Session:
    """The second session: a world on ``room`` (from ``start``), its own noise, and the encoders'
    travel carried from step to step; ``moved`` is the robot's true path length."""

    def __init__(self, room, sensor, seed, start=None):
        self.world = World(room.arena, sensor, room.start if start is None else start, (0, 0))
        self.world_rng, self.encoder_rng = episode_rngs(SESSION_TWO + seed)
        self.odometry = WheelOdometry()
        self.travel = np.zeros(2)
        self.moved = 0.0

    def sense(self):
        """This period's scan and the encoders' travel since the last ``move``."""
        readings, _ = self.world.read_sensors(self.world_rng)
        return readings, self.travel

    def move(self, v, omega):
        before = self.world.pose
        motion = self.world.step(v, omega, self.world_rng)
        assert not motion.collided, "the loop drove into an obstacle"
        self.moved += math.hypot(*(self.world.pose[:2] - before[:2]))
        self.travel = self.odometry.read(motion.v, motion.omega, DT, self.encoder_rng)


def hidden(saved_map, centre, inner, outer):
    """``saved_map`` with the cells whose centres lie ``inner`` to ``outer`` metres from
    ``centre`` never scanned."""
    rows, cols = saved_map.log_odds.shape
    x = saved_map.origin[0] + (np.arange(cols) + 0.5) * saved_map.resolution
    y = saved_map.origin[1] + (np.arange(rows) + 0.5) * saved_map.resolution
    distance = np.hypot(*np.meshgrid(x - centre[0], y - centre[1]))
    ring = (distance >= inner) & (distance < outer)
    return SavedMap(
        np.where(ring, 0.0, saved_map.log_odds),
        saved_map.observed & ~ring,
        saved_map.resolution,
        saved_map.origin,
        saved_map.model,
        saved_map.planning_box,
    )
