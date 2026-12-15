"""Environments that report ``info["action_mask"]``, for the action-mask tests."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import gymnasium as gym
import numpy as np

# Legal actions of the four, by step: every pattern has at least one legal action, and together
# they make every action illegal somewhere and the only legal one somewhere else.
PATTERNS = ((1, 0, 1, 1), (0, 1, 1, 0), (1, 1, 0, 1), (0, 0, 1, 0))
ACTIONS = 4


class MaskedChoiceEnv(gym.Env):
    """
    Episodes of ``length`` steps over ``Discrete(4)``. Step t of episode k is legal on
    ``patterns[(k + t) % len(patterns)]``; the observation is that mask as floats plus the share of
    the episode played, so the observation dimension is 5. An action pays ``payoffs[action]``;
    ``illegal`` counts the illegal actions taken.

    Args:
        length: Steps per episode.
        patterns: The masks to cycle through.
        payoffs: Reward of each action.
        end: How the last step ends: ``"terminated"`` or ``"truncated"``.
        last_mask: The mask of the last observation: ``"none"`` (all false) or ``"pattern"``.
        in_place: Report the same array every time, rewritten in place, as an environment that
            keeps its mask in a buffer would.
        unmasked_steps: Step numbers (1-based) whose ``info`` has no mask.
        report: Whether to report masks at all.
    """

    observation_space = gym.spaces.Box(-1.0, 1.0, (ACTIONS + 1,), np.float64)
    action_space = gym.spaces.Discrete(ACTIONS)

    def __init__(
        self,
        length: int = 5,
        patterns: Sequence[Sequence[int]] = PATTERNS,
        payoffs: Sequence[float] = (0.0, 1.0, 2.0, 3.0),
        end: str = "terminated",
        last_mask: str = "none",
        in_place: bool = False,
        unmasked_steps: Sequence[int] = (),
        report: bool = True,
    ) -> None:
        self.length, self.patterns, self.payoffs = length, [tuple(p) for p in patterns], payoffs
        self.end, self.last_mask, self.in_place = end, last_mask, in_place
        self.unmasked_steps, self.report = set(unmasked_steps), report
        self.episode, self.t = -1, 0
        self.illegal = 0
        self.legal_now = np.ones(ACTIONS, dtype=bool)
        self.reported: list[np.ndarray] = []  # a copy of every mask reported, in order
        self._buffer = np.zeros(ACTIONS, dtype=np.int8)

    def _mask(self) -> np.ndarray:
        last = self.t >= self.length
        if last and self.last_mask == "none":
            legal = np.zeros(ACTIONS, dtype=np.int8)
        else:
            legal = np.array(self.patterns[(self.episode + self.t) % len(self.patterns)], np.int8)
        self.legal_now = legal.astype(bool)
        if self.in_place:
            self._buffer[:] = legal
            return self._buffer
        return legal

    def _observation(self) -> np.ndarray:
        return np.append(self.legal_now.astype(np.float64), self.t / self.length)

    def _info(self) -> dict[str, Any]:
        mask = self._mask()
        if not self.report or self.t in self.unmasked_steps:
            return {}
        self.reported.append(np.array(mask, dtype=bool))
        return {"action_mask": mask}

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        self.episode, self.t = self.episode + 1, 0
        info = self._info()
        return self._observation(), info

    def step(self, action: Any):
        action = int(action)
        self.illegal += int(not self.legal_now[action])
        reward = float(self.payoffs[action])
        self.t += 1
        info = self._info()
        last = self.t >= self.length
        terminated = last and self.end == "terminated"
        truncated = last and self.end == "truncated"
        return self._observation(), reward, terminated, truncated, info


class AllLegalMask(gym.Wrapper):
    """Adds a mask with every action legal to the ``info`` of each reset and step."""

    def _with_mask(self, info: dict[str, Any]) -> dict[str, Any]:
        return {**info, "action_mask": np.ones(int(self.env.action_space.n), dtype=np.int8)}

    def reset(self, **kwargs: Any):
        observation, info = self.env.reset(**kwargs)
        return observation, self._with_mask(info)

    def step(self, action: Any):
        observation, reward, terminated, truncated, info = self.env.step(action)
        return observation, reward, terminated, truncated, self._with_mask(info)
