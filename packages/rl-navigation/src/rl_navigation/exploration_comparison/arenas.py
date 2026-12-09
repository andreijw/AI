"""What an episode is played on: a seeded layout, or one of the hand-built arenas.

:func:`layout_case` draws the 5 x 5 m layouts (``LayoutParams``'s defaults, six obstacles) or,
with ``big``, ``SLAM-4``'s 10 x 10 m ``BIG_ARENA``, from the layout's own stream
``SeedSequence([seed, LAYOUT_STREAM])``; the explorer starts at the layout's start pose and its
goal is ignored. :data:`EDGE_CASES` are the hand-built arenas, 5 x 3 m each, three starts in
the left room:

- ``door``: two rooms joined by a 0.6 m door in a 0.1 m wall;
- ``corridor``: two rooms joined by a 0.5 m corridor, 1 m long;
- ``gap``: a room behind a 0.15 m gap, which the robot (0.2 m across) cannot pass: complete by
  the stop rule without entering it;
- ``dropout``: ``door`` with 30 % of the lidar's readings dropped.

A mapped opening passes the frontier search from 7 cells (0.35 m) at 5 cm, so the door and the
corridor leave 0.25 and 0.15 m of slack for map noise at the jambs and the follower's error.
"""

import math
from dataclasses import dataclass

import numpy as np

from rl_navigation.sim.geometry import Arena
from rl_navigation.sim.layouts import LayoutParams, generate_layout
from rl_navigation.slam.scan_evaluation import BIG_ARENA

#: The second word of a layout's ``SeedSequence([seed, LAYOUT_STREAM])``.
LAYOUT_STREAM = 0x1A70


@dataclass(frozen=True)
class Case:
    """An arena and a start pose to explore from.

    Args:
        name: The case's name (``"layout 12000"``, ``"door 0"``).
        arena: The arena.
        start: ``(x, y, theta)`` the start pose, the map's frame.
        dropout_prob: The lidar's dropout probability.
    """

    name: str
    arena: Arena
    start: tuple[float, float, float]
    dropout_prob: float = 0.0


def layout_case(seed: int, *, big: bool = False) -> Case:
    """Layout ``seed``: a 5 x 5 m layout, or a 10 x 10 m one with ``big``."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, LAYOUT_STREAM]))
    layout = generate_layout(rng, BIG_ARENA if big else LayoutParams())
    start = (float(layout.start[0]), float(layout.start[1]), float(layout.start[2]))
    return Case(f"layout {seed}", layout.arena, start)


def _two_rooms(opening: float) -> Arena:
    """5 x 3 m, a 0.1 m wall at x = 2.5 with an opening of ``opening`` metres centred on y = 1.5."""
    low, high = 1.5 - opening / 2.0, 1.5 + opening / 2.0
    return Arena(5.0, 3.0, boxes=np.array([[2.45, 0.0, 2.55, low], [2.45, high, 2.55, 3.0]]))


_STARTS = ((0.6, 0.6, 0.0), (1.2, 2.3, math.pi / 2.0), (1.8, 1.5, math.pi))
_ARENAS = {
    "door": (_two_rooms(0.6), 0.0),
    "corridor": (
        Arena(5.0, 3.0, boxes=np.array([[2.0, 0.0, 3.0, 1.25], [2.0, 1.75, 3.0, 3.0]])),
        0.0,
    ),
    "gap": (_two_rooms(0.15), 0.0),
    "dropout": (_two_rooms(0.6), 0.3),
}
EDGE_CASES = tuple(
    Case(f"{name} {k}", arena, start, dropout)
    for name, (arena, dropout) in _ARENAS.items()
    for k, start in enumerate(_STARTS)
)
