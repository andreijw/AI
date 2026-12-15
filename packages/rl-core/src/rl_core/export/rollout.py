"""The observations an agent meets when it acts greedily, for checking an export on real inputs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import numpy.typing as npt

from rl_core.agents.action_masks import legal_logits
from rl_core.agents.base_agent import BaseAgent
from rl_core.agents.inference import InferencePolicy
from rl_core.challenges.challenge import ChallengeEnv
from rl_core.environments.action_masks import action_mask_from_info, choose_action
from rl_core.export.verify import ATOL, RTOL, near_ties

__all__ = ["Agreement", "GreedyRollout", "greedy_rollout", "policy_disagreements"]


@dataclass(frozen=True)
class GreedyRollout:
    """Each step's raw observation (before any normalisation), shape (steps, input), the action
    the agent took on it in evaluation mode, and, from an environment that reports
    ``info["action_mask"]``, the legal actions it chose among, shape (steps, actions)."""

    observations: npt.NDArray[np.float32]
    actions: list[int | npt.NDArray[np.floating]]
    action_masks: npt.NDArray[np.bool_] | None = None


def greedy_rollout(
    env: ChallengeEnv, agent: BaseAgent, episodes: int, seed: int | None = None
) -> GreedyRollout:
    """
    Play ``episodes`` greedy episodes (``select_action(..., training=False)``, no learning, the
    normalisation statistics only read) and record what the agent saw and did, among the legal
    actions when the environment reports masks. The first reset takes ``seed``; later ones
    continue the environment's generator.
    """
    observations: list[npt.NDArray[np.float32]] = []
    actions: list[int | npt.NDArray[np.floating]] = []
    masks: list[npt.NDArray[np.bool_]] = []
    for episode in range(episodes):
        obs, info = env.reset(seed=seed if episode == 0 else None)
        done = False
        while not done:
            raw = np.asarray(obs, dtype=np.float32).ravel()
            mask = action_mask_from_info(info, agent.action_dim)
            normalized = agent.normalize_observation(obs, training=False)
            action = choose_action(agent, normalized, mask, False, f"step {len(actions) + 1}")
            observations.append(raw)
            actions.append(action)
            if mask is not None:
                masks.append(mask)
            obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
    if masks and len(masks) != len(actions):
        raise ValueError("the environment reported info['action_mask'] on some steps only")
    return GreedyRollout(
        np.array(observations, dtype=np.float32), actions, np.array(masks) if masks else None
    )


class Agreement(NamedTuple):
    """Steps on which the exported policy acts unlike the agent (``mismatches``), and discrete steps
    where it does only because its two best outputs are within the tolerance (``near_ties``: the
    agent's float64 sums may round differently, as a folded dueling network's do)."""

    mismatches: int
    near_ties: int


def policy_disagreements(policy: InferencePolicy, rollout: GreedyRollout) -> Agreement:
    """Compare the exported policy, in NumPy, with the agent's actions over the rollout: a
    different discrete action is a mismatch unless it is a near-tie, and a continuous action is
    one outside the verification tolerance. With masks the exported policy chooses among the
    legal actions the agent chose among, and a near-tie is one between legal outputs."""
    mismatches = ties = 0
    masks = rollout.action_masks
    for step, (obs, taken) in enumerate(zip(rollout.observations, rollout.actions, strict=True)):
        exact = obs.astype(np.float64)
        mask = None if masks is None else masks[step]
        ours = policy.act(exact, mask)
        if policy.discrete:
            if ours != taken:
                outputs = policy.outputs(exact)
                tied = bool(near_ties(outputs if mask is None else legal_logits(outputs, mask))[0])
                ties += int(tied)
                mismatches += int(not tied)
        else:
            expected = np.asarray(taken, dtype=np.float64)
            mismatches += int(not np.allclose(ours, expected, rtol=RTOL, atol=ATOL))
    return Agreement(mismatches, ties)
