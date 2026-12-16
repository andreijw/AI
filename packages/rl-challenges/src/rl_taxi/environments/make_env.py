"""Factory functions for creating Gymnasium Taxi environments."""

from __future__ import annotations

from typing import Any

from rl_core.environments import env_from_config

from .taxi_env import TAXI_ID, TaxiEnv

# Each environment setting a Taxi config may set, by its config name, with its default. Not the
# frame stack and the other observation options: Taxi's state is fully observed (see TaxiEnv).
ENV_DEFAULTS: dict[str, Any] = {
    "name": TAXI_ID,
    "max_episode_steps": 200,
    "obs_noise_std": 0.0,
    "action_mask": True,
}


def make_env(
    env_name: str = TAXI_ID,
    render_mode: str | None = None,
    max_episode_steps: int = 200,
    seed: int | None = None,
    obs_noise_std: float = 0.0,
    action_mask: bool = True,
) -> TaxiEnv:
    """
    Create a Taxi environment.

    Args:
        env_name: Name of the Gymnasium environment (default: "Taxi-v4").
        render_mode: Rendering mode ('human', 'ansi', 'rgb_array', or None).
        max_episode_steps: Maximum steps per episode (default: 200).
        seed: Random seed for reproducibility.
        obs_noise_std: Standard deviation of Gaussian noise added to the one-hot.
        action_mask: Whether the environment reports ``info["action_mask"]`` (default: True).

    Returns:
        TaxiEnv instance.
    """
    return TaxiEnv(
        env_name=env_name,
        render_mode=render_mode,
        max_episode_steps=max_episode_steps,
        seed=seed,
        obs_noise_std=obs_noise_std,
        action_mask=action_mask,
    )


def make_env_from_config(config: dict[str, Any]) -> TaxiEnv:
    """
    Create a Taxi environment from a configuration dictionary.

    Raises:
        ValueError: If the config sets a setting Taxi does not support (see ENV_DEFAULTS).
    """
    return env_from_config(make_env, config, ENV_DEFAULTS)
