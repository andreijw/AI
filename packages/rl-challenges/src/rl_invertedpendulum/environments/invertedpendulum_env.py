"""Inverted pendulum environment wrapper for reinforcement learning."""

from __future__ import annotations

from types import MappingProxyType
from typing import Unpack

from rl_core.environments import BaseEnvWrapper, ObservationOptions


class InvertedPendulumEnv(BaseEnvWrapper):
    """
    Wrapper around Gymnasium's InvertedPendulum-v5 (MuJoCo).

    A pole hinged on a cart that slides along a rail. It observes 4 values: the cart's position,
    the pole's angle, then their velocities. It takes one force on the cart in [-3, 3]. Every step
    the pole stays upright earns 1; the episode terminates, with no reward for that step, when the
    pole leans more than 0.2 rad or a value is no longer finite, and is truncated at the 1000-step
    limit, so the best return is 1000.
    Seeding, observation noise and episode statistics come from
    :class:`rl_core.environments.BaseEnvWrapper`; actions pass through unchanged. Action noise,
    domain randomization and Gymnasium's own options (``reset_noise_scale``, ``xml_file``) are not
    supported.
    """

    # [x, θ, ẋ, θ̇]: the cart's and the pole's speeds.
    VELOCITY_INDICES = MappingProxyType({"InvertedPendulum-v5": (2, 3)})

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
            env_name: Gymnasium environment id ("InvertedPendulum-v5").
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
