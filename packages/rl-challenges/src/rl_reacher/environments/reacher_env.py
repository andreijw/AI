"""Reacher environment wrapper for reinforcement learning."""

from __future__ import annotations

from types import MappingProxyType
from typing import Unpack

from rl_core.environments import BaseEnvWrapper, ObservationOptions


class ReacherEnv(BaseEnvWrapper):
    """
    Wrapper around Gymnasium's Reacher-v5 (MuJoCo).

    A two-joint arm on a table, its base fixed at the centre, brings its fingertip to a target
    drawn within 0.2 of the base at every reset. It observes 10 values: the cosines of the two
    joint angles, then their sines, the target's x and y, the two joint speeds, and the
    fingertip's x and y from the target. It takes two torques, one per joint, in [-1, 1]. Every
    step costs the fingertip's distance to the target and the squared torques, so every return is
    negative and an arm that moves at random does worse than one that does not move. Nothing ends
    an episode early: reaching the target does not either, and every episode is truncated at the
    50-step limit.

    Seeding, observation noise and episode statistics come from
    :class:`rl_core.environments.BaseEnvWrapper`; actions pass through unchanged. Action noise,
    domain randomization and Gymnasium's own options (``reward_dist_weight``,
    ``reward_control_weight``, ``xml_file``) are not supported.
    """

    # [cos q1, cos q2, sin q1, sin q2, target x, y, joint speeds 1, 2, fingertip - target x, y]
    VELOCITY_INDICES = MappingProxyType({"Reacher-v5": (6, 7)})

    def __init__(
        self,
        env_name: str = "Reacher-v5",
        render_mode: str | None = None,
        max_episode_steps: int = 50,
        seed: int | None = None,
        obs_noise_std: float = 0.0,
        **observation: Unpack[ObservationOptions],
    ) -> None:
        """
        Initialize the Reacher environment wrapper.

        Args:
            env_name: Gymnasium environment id ("Reacher-v5").
            render_mode: Rendering mode ('human', 'rgb_array', or None).
            max_episode_steps: Maximum steps per episode (default: 50, Gymnasium's).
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
