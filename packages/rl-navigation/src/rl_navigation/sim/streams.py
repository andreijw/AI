"""The named random streams of the simulator's seeded runs, defined once.

A run draws each source of randomness from its own ``SeedSequence([seed, <STREAM>])``, so that a
layout, the world's noise and the encoders' noise stay independent and a change to one leaves the
others' draws as they were. The exploration comparison, the planning comparison's SLAM rows and
the ROS sim bridge (``rl_ros.sim_robot``) all use these, so a ``seed`` in one is the same run in
the others. The values are part of every judged result: changing one changes those results.

Imports NumPy.
"""

import numpy as np

#: The second word of a layout's ``SeedSequence([seed, LAYOUT_STREAM])``.
LAYOUT_STREAM = 0x1A70
#: The second word of the world's ``SeedSequence([seed, WORLD_STREAM])`` (the lidar's noise and
#: the wheels').
WORLD_STREAM = 0x3071D
#: The second word of the encoders' ``SeedSequence([seed, ENCODER_STREAM])``.
ENCODER_STREAM = 0xE7C0


def episode_rngs(seed: int) -> tuple[np.random.Generator, np.random.Generator]:
    """The world's and the encoders' generators of run ``seed``, fresh on each call."""
    world, encoder = (
        np.random.default_rng(np.random.SeedSequence([seed, stream]))
        for stream in (WORLD_STREAM, ENCODER_STREAM)
    )
    return world, encoder
