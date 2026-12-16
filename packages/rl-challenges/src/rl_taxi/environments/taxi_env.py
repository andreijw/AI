"""Taxi environment wrapper: Gymnasium's discrete state as a one-hot, and its action mask on or off."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np

from rl_core.environments import ACTION_MASK_KEY, BaseEnvWrapper
from rl_core.utils import check_bool

TAXI_ID = "Taxi-v4"

# Gymnasium registers Taxi-v4 from 1.3.0; rl-challenges keeps its Gymnasium floor at 1.0.0
# (maintainer's decision, 2026-12-16), so an older Gymnasium is told what Taxi needs.
TAXI_GYMNASIUM_HINT = (
    "{env_name} needs Gymnasium 1.3 or later (this is Gymnasium {version}): upgrade it in the "
    "virtual environment, from the checkout's root, with `pip install --upgrade gymnasium -c "
    "requirements-lock.txt`"
)


class TaxiEnv(BaseEnvWrapper):
    """
    Wrapper around Gymnasium's Taxi-v4.

    A taxi on a 5x5 grid with walls picks a passenger up at one of four stands and drops them at
    another. Gymnasium's observation is one integer of 500 (taxi row and column, where the
    passenger is, the destination); the agent observes its one-hot, 500 float32 entries, the
    vector ``gym.spaces.flatdim`` already sizes the agent for. Six actions: south, north, east,
    west, pickup, drop-off. Every step costs -1, the drop-off at the destination pays +20 and
    ends the episode, an illegal pickup or drop-off costs -10; the episode is truncated at 200
    steps.

    Gymnasium reports ``info["action_mask"]`` on every reset and step: 1 for the actions that
    are legal now (no move into a wall, no pickup without the passenger there, a drop-off only
    with the passenger aboard at a stand). With ``action_mask`` off the wrapper removes it, and
    the trainer then runs the agent as it would on any unmasked environment; nothing else about
    the episode changes. ``info["is_success"]`` says whether the passenger has been delivered:
    Taxi terminates only on a delivery.

    Seeding, observation noise (added to the one-hot) and episode statistics come from
    :class:`rl_core.environments.BaseEnvWrapper`. Frame stacking, frame differences and the
    velocity mask are not supported: the state is fully observed, and the base builds a stacked
    space from Gymnasium's ``Discrete`` space before the one-hot replaces it. Action noise,
    domain randomization and Gymnasium's own options (``is_rainy``, ``fickle_passenger``) are not
    supported either.
    """

    def __init__(
        self,
        env_name: str = TAXI_ID,
        render_mode: str | None = None,
        max_episode_steps: int = 200,
        seed: int | None = None,
        obs_noise_std: float = 0.0,
        action_mask: bool = True,
    ) -> None:
        """
        Initialize the Taxi environment wrapper.

        Args:
            env_name: Name of the Gymnasium environment (default: "Taxi-v4").
            render_mode: Rendering mode ('human', 'ansi', 'rgb_array', or None).
            max_episode_steps: Maximum steps per episode (default: 200).
            seed: Random seed. Applied on the first reset; later resets continue the sequence,
                so runs are reproducible and episodes differ from one another.
            obs_noise_std: Standard deviation of Gaussian noise added to the one-hot.
            action_mask: Whether ``reset`` and ``step`` report ``info["action_mask"]`` (default:
                True, as Gymnasium does).

        Raises:
            ImportError: If ``env_name`` is Taxi-v4 and this Gymnasium predates it.
            ValueError: If ``action_mask`` is not a boolean, or the environment's observations
                are not ``Discrete`` states.
        """
        super().__init__(env_name, render_mode, max_episode_steps, seed, obs_noise_std)
        self.action_mask = check_bool("action_mask", action_mask)
        _require_registered(env_name)
        self._make_env()
        states = self.env.observation_space
        if not isinstance(states, gym.spaces.Discrete):
            self.env.close()
            raise ValueError(
                f"TaxiEnv observes a one-hot of Discrete states; {env_name} observes {states}"
            )
        self._states = states
        self.observation_space = gym.spaces.Box(0.0, 1.0, (int(states.n),), np.float32)

    def _observe(self, obs: Any, first: bool) -> np.ndarray:
        """The one-hot of Gymnasium's state, then the base's noise."""
        one_hot = np.asarray(gym.spaces.flatten(self._states, obs), dtype=np.float32)
        return super()._observe(one_hot, first)

    def _report(self, info: dict[str, Any]) -> dict[str, Any]:
        """``info`` without the action mask when the mask is off."""
        if not self.action_mask:
            info.pop(ACTION_MASK_KEY, None)
        return info

    def reset(
        self, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        obs, info = super().reset(seed=seed, options=options)
        return obs, self._report(info)

    def step(self, action: Any) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        obs, reward, terminated, truncated, info = super().step(action)
        info["is_success"] = bool(terminated)
        return obs, reward, terminated, truncated, self._report(info)


def _require_registered(env_name: str) -> None:
    """
    Raises:
        ImportError: If ``env_name`` is Taxi-v4 and Gymnasium does not register it (before 1.3),
            naming the upgrade. Another unknown id is left to ``gym.make``.
    """
    if env_name != TAXI_ID:
        return
    try:
        gym.spec(env_name)
    except gym.error.Error as error:
        raise ImportError(
            TAXI_GYMNASIUM_HINT.format(env_name=env_name, version=gym.__version__)
        ) from error
