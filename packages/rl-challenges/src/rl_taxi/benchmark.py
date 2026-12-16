"""Taxi-v4 benchmark challenge implementation."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar

from rl_core.agents import BaseAgent, DQNAgent, PPOAgent, RandomAgent
from rl_core.challenges import BenchmarkChallenge, register_challenge
from rl_taxi.environments import make_env_from_config
from rl_taxi.environments.taxi_env import TaxiEnv


@register_challenge
class TaxiChallenge(BenchmarkChallenge):
    """Taxi-v4 pickup-and-delivery benchmark challenge, with the environment's action mask.

    The committed configs report the mask; each has a twin with ``environment.action_mask: false``
    (``configs/taxi_*_unmasked.yaml``), which ``train.py`` runs by name and the benchmark through
    ``--config-dir``.
    """

    AGENT_CLASSES: ClassVar[dict[str, type[BaseAgent]]] = {
        "random": RandomAgent,
        "ppo": PPOAgent,
        "dqn": DQNAgent,
    }
    CONFIG_MAP: ClassVar[dict[str, str]] = {
        "random": "taxi_default.yaml",
        "ppo": "taxi_ppo.yaml",
        "dqn": "taxi_dqn.yaml",
    }

    @property
    def name(self) -> str:
        return "Taxi-v4"

    @property
    def key(self) -> str:
        return "taxi"

    @property
    def solve_threshold(self) -> float | None:
        # Not Gymnasium's 8: the optimal policy averages 7.93 from Taxi-v4's 300 start states, so
        # a perfect agent's 100-episode average is below 8 in 60% of windows; it is never below 7
        # (maintainer's decision, 2026-12-16; docs/learn/challenges/taxi.md).
        return 7.0

    @property
    def default_episodes(self) -> int:
        return 2000

    def make_env(self, env_config: Mapping[str, Any], render_mode: str | None) -> TaxiEnv:
        return make_env_from_config({**env_config, "render_mode": render_mode})
