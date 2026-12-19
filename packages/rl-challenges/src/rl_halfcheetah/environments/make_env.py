"""Factory function for creating the Gymnasium HalfCheetah environment."""

from __future__ import annotations

from typing import Any

from rl_core.environments import OBSERVATION_DEFAULTS, env_from_config

from .halfcheetah_env import HalfCheetahEnv

# Each environment setting a HalfCheetah config may set, by its config name, with its default.
ENV_DEFAULTS: dict[str, Any] = {
    "name": "HalfCheetah-v5",
    "max_episode_steps": 1000,
    "obs_noise_std": 0.0,
    **OBSERVATION_DEFAULTS,
}


def make_env_from_config(config: dict[str, Any]) -> HalfCheetahEnv:
    """
    Create a HalfCheetah-v5 environment from a configuration dictionary.

    Raises:
        ValueError: If the config sets a setting HalfCheetah does not support (see ENV_DEFAULTS).
        ImportError: If MuJoCo is not installed.
    """
    return env_from_config(HalfCheetahEnv, config, ENV_DEFAULTS)
