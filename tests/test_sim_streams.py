"""rl_navigation.sim.streams: the named streams of the simulator's seeded runs."""

import numpy as np

from rl_navigation.sim.streams import ENCODER_STREAM, WORLD_STREAM, episode_rngs


def test_episode_rngs_are_the_world_and_encoder_streams_of_the_seed():
    world, encoder = episode_rngs(12000)
    expected = [
        np.random.default_rng(np.random.SeedSequence([12000, stream])).random(5)
        for stream in (WORLD_STREAM, ENCODER_STREAM)
    ]
    np.testing.assert_array_equal(world.random(5), expected[0])
    np.testing.assert_array_equal(encoder.random(5), expected[1])


def test_each_call_starts_the_streams_afresh():
    first, _ = episode_rngs(3)
    second, _ = episode_rngs(3)
    np.testing.assert_array_equal(first.random(3), second.random(3))
