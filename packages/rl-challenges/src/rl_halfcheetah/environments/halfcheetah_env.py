"""HalfCheetah environment wrapper for reinforcement learning."""

from __future__ import annotations

from types import MappingProxyType
from typing import Unpack

from rl_core.environments import BaseEnvWrapper, ObservationOptions


class HalfCheetahEnv(BaseEnvWrapper):
    """
    Wrapper around Gymnasium's HalfCheetah-v5 (MuJoCo).

    A two-legged robot in a plane: a torso with a back and a front leg, each a thigh, a shin and
    a foot. It observes 17 values: the torso's height and pitch, the six joint angles, then the
    torso's forward and vertical speeds, its pitch rate and the six joints' speeds. It takes six
    torques, one per joint, in [-1, 1]. Every step earns the torso's forward speed less 0.1 times
    the squared torques, so a step backwards earns less than 0. Nothing ends an episode early:
    there is no unhealthy state, even upside down, and every episode is truncated at the
    1000-step limit. Forward speed has no cap, so neither has the return.

    Seeding, observation noise and episode statistics come from
    :class:`rl_core.environments.BaseEnvWrapper`; actions pass through unchanged. Action noise,
    domain randomization and Gymnasium's own options (``forward_reward_weight``,
    ``ctrl_cost_weight``, ``reset_noise_scale``, ``xml_file``) are not supported.
    """

    # [height, pitch, 6 joint angles, ẋ, ż, pitch rate, 6 joint speeds]
    VELOCITY_INDICES = MappingProxyType({"HalfCheetah-v5": (8, 9, 10, 11, 12, 13, 14, 15, 16)})

    def __init__(
        self,
        env_name: str = "HalfCheetah-v5",
        render_mode: str | None = None,
        max_episode_steps: int = 1000,
        seed: int | None = None,
        obs_noise_std: float = 0.0,
        **observation: Unpack[ObservationOptions],
    ) -> None:
        """
        Initialize the HalfCheetah environment wrapper.

        Args:
            env_name: Gymnasium environment id ("HalfCheetah-v5").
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
        # Film through the model's camera that follows the cheetah: Gymnasium 1.4 renders
        # rgb_array through a free camera that ignores its trackbodyid, and the cheetah leaves it.
        self._make_env(camera_name="track")
