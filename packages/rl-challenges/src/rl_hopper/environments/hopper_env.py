"""Hopper environment wrapper for reinforcement learning."""

from __future__ import annotations

from types import MappingProxyType
from typing import Unpack

from rl_core.environments import BaseEnvWrapper, ObservationOptions


class HopperEnv(BaseEnvWrapper):
    """
    Wrapper around Gymnasium's Hopper-v5 (MuJoCo).

    A one-legged robot in a plane: a torso on a thigh, a leg and a foot, joined by three hinges.
    It observes 11 values: the torso's height and angle, the thigh, leg and foot hinge angles,
    then the torso's forward and vertical speeds, its angular speed and the three hinges'. It
    takes three torques, one per hinge, in [-1, 1]. Every healthy step earns 1 plus the torso's
    forward speed less 0.001 times the squared torques; the episode terminates, with no healthy
    reward for that step, when the hopper is unhealthy (its height below 0.7, its torso tilted
    beyond 0.2 rad, or a value beyond ±100), and is truncated at the 1000-step limit. Forward
    speed has no cap, so neither has the return.

    Seeding, observation noise and episode statistics come from
    :class:`rl_core.environments.BaseEnvWrapper`; actions pass through unchanged. Action noise,
    domain randomization and Gymnasium's own options (``healthy_*``, ``reset_noise_scale``,
    ``xml_file``) are not supported.
    """

    # [height, torso, thigh, leg, foot, ẋ, ż, torso, thigh, leg and foot angular speeds]
    VELOCITY_INDICES = MappingProxyType({"Hopper-v5": (5, 6, 7, 8, 9, 10)})

    def __init__(
        self,
        env_name: str = "Hopper-v5",
        render_mode: str | None = None,
        max_episode_steps: int = 1000,
        seed: int | None = None,
        obs_noise_std: float = 0.0,
        **observation: Unpack[ObservationOptions],
    ) -> None:
        """
        Initialize the Hopper environment wrapper.

        Args:
            env_name: Gymnasium environment id ("Hopper-v5").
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
        # Film through the model's camera that follows the hopper: Gymnasium 1.4 renders
        # rgb_array through a free camera that ignores its trackbodyid, and the hopper leaves it.
        self._make_env(camera_name="track")
