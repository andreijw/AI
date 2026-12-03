"""Where a SLAM front end keeps its grid and its pose: the arena grown by a margin.

A robot knows the size of the room it maps (configuration, not the simulator's state). The SLAM
grid covers that room grown by :data:`BOUNDS_MARGIN` on every side, so that a drifting pose and the
scans it maps stay inside the grid; a pose outside the grown room is rejected. The robot-side loop
(:mod:`rl_navigation.autonomy`) and the desk tools that score SLAM (``evaluation``,
``scan_evaluation``) build the same frame from these functions.

Imports ``rl_navigation.sim`` only.
"""

import math

from rl_navigation.sim.geometry import Arena

# The filter's pose must stay within the arena grown by this many metres.
BOUNDS_MARGIN = 1.0


def arena_bounds(arena: Arena, margin: float = BOUNDS_MARGIN) -> tuple[float, float, float, float]:
    """``(x_min, y_min, x_max, y_max)`` of the arena grown by ``margin``: where a SLAM filter's
    pose must stay."""
    return (-margin, -margin, arena.width + margin, arena.height + margin)


def arena_frame(
    arena: Arena, resolution: float, margin: float = BOUNDS_MARGIN
) -> tuple[tuple[int, int], tuple[float, float]]:
    """``(shape, origin)`` of a grid covering the arena grown by ``margin`` on every side."""
    rows = math.ceil((arena.height + 2.0 * margin) / resolution - 1e-9)
    cols = math.ceil((arena.width + 2.0 * margin) / resolution - 1e-9)
    return (rows, cols), (-margin, -margin)
