"""Inverted pendulum environment wrapper (single and double) for reinforcement learning."""

from __future__ import annotations

from types import MappingProxyType
from typing import Unpack

from rl_core.environments import BaseEnvWrapper, ObservationOptions


class InvertedPendulumEnv(BaseEnvWrapper):
    """
    Wrapper around Gymnasium's InvertedPendulum-v5 and InvertedDoublePendulum-v5 (MuJoCo).

    InvertedPendulum-v5: a pole hinged on a cart that slides along a rail. It observes 4 values:
    the cart's position, the pole's angle, then their velocities. It takes one force on the cart
    in [-3, 3]. Every step the pole stays upright earns 1; the episode terminates, with no reward
    for that step, when the pole leans more than 0.2 rad or a value is no longer finite, and is
    truncated at the 1000-step limit, so the best return is 1000.

    InvertedDoublePendulum-v5: a second pole hinged on top of the first. It observes 9 values: the
    cart's position, the sines then the cosines of the two hinge angles, the cart's and the hinges'
    velocities, and the cart's constraint force (always 0 in v5, kept so the observation stays
    Gymnasium's). It takes one force in [-1, 1]. Every step earns 10 less penalties for the tip's
    distance from upright and the hinges' speeds (about 9.35 at best); the episode terminates, with
    no healthy reward for that step, when the tip drops to a height of 1 or below, and is truncated
    at the 1000-step limit, so the best return is about 9,350.

    Seeding, observation noise and episode statistics come from
    :class:`rl_core.environments.BaseEnvWrapper`; actions pass through unchanged. Action noise,
    domain randomization and Gymnasium's own options (``reset_noise_scale``, ``xml_file``) are not
    supported.
    """

    # The cart's and the poles' speeds: [x, θ, ẋ, θ̇] and
    # [x, sin θ1, sin θ2, cos θ1, cos θ2, ẋ, ω1, ω2, constraint force].
    VELOCITY_INDICES = MappingProxyType(
        {"InvertedPendulum-v5": (2, 3), "InvertedDoublePendulum-v5": (5, 6, 7)}
    )

    def __init__(
        self,
        env_name: str = "InvertedPendulum-v5",
        render_mode: str | None = None,
        max_episode_steps: int = 1000,
        seed: int | None = None,
        obs_noise_std: float = 0.0,
        **observation: Unpack[ObservationOptions],
    ) -> None:
        """
        Initialize the inverted pendulum environment wrapper.

        Args:
            env_name: Gymnasium environment id ("InvertedPendulum-v5" or
                "InvertedDoublePendulum-v5").
            render_mode: Rendering mode ('human', 'rgb_array', or None).
            max_episode_steps: Maximum steps per episode (default: 1000, Gymnasium's).
            seed: Random seed. Applied on the first reset; later resets continue the sequence,
                so runs are reproducible and episodes differ from one another.
            obs_noise_std: Standard deviation of Gaussian noise added to observations.
            observation: The observation settings (``ObservationOptions``); see
                :class:`rl_core.environments.BaseEnvWrapper`.

        Raises:
            ValueError: If a setting is invalid.
            ImportError: If MuJoCo (rl-challenges' mujoco extra) is not installed, naming how to
                install it here (:class:`rl_core.environments.BaseEnvWrapper` checks).
        """
        super().__init__(
            env_name, render_mode, max_episode_steps, seed, obs_noise_std, **observation
        )
        self._make_env()
