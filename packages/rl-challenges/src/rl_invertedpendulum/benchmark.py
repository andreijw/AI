"""InvertedPendulum-v5 and InvertedDoublePendulum-v5 benchmark challenge implementations."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar

from rl_core.agents import BaseAgent, ContinuousRandomAgent, SACAgent, TD3Agent
from rl_core.challenges import (
    BenchmarkChallenge,
    ChallengeEnv,
    register_challenge,
    with_box_action_bounds,
)
from rl_invertedpendulum.environments import (
    InvertedPendulumEnv,
    make_double_env_from_config,
    make_env_from_config,
)


@register_challenge
class InvertedPendulumChallenge(BenchmarkChallenge):
    """InvertedPendulum-v5: balance a pole on a cart with one force (needs MuJoCo)."""

    AGENT_CLASSES: ClassVar[dict[str, type[BaseAgent]]] = {
        "random": ContinuousRandomAgent,
        "sac": SACAgent,
        "td3": TD3Agent,
    }
    CONFIG_MAP: ClassVar[dict[str, str]] = {
        "random": "invertedpendulum_default.yaml",
        "sac": "invertedpendulum_sac.yaml",
        "td3": "invertedpendulum_td3.yaml",
    }

    @property
    def name(self) -> str:
        return "InvertedPendulum-v5"

    @property
    def key(self) -> str:
        return "invertedpendulum"

    @property
    def solve_threshold(self) -> float | None:
        return 950.0

    @property
    def default_episodes(self) -> int:
        return 500

    def make_env(
        self, env_config: Mapping[str, Any], render_mode: str | None
    ) -> InvertedPendulumEnv:
        return make_env_from_config({**env_config, "render_mode": render_mode})

    def agent_config(self, agent_config: Mapping[str, Any], env: ChallengeEnv) -> dict[str, Any]:
        """The agent's config with the environment's force bounds (±3), unless it sets its own."""
        return with_box_action_bounds(agent_config, env, self.name)


@register_challenge
class InvertedDoublePendulumChallenge(BenchmarkChallenge):
    """InvertedDoublePendulum-v5: balance two stacked poles on a cart with one force (needs MuJoCo)."""

    AGENT_CLASSES: ClassVar[dict[str, type[BaseAgent]]] = {
        "random": ContinuousRandomAgent,
        "sac": SACAgent,
        "td3": TD3Agent,
    }
    CONFIG_MAP: ClassVar[dict[str, str]] = {
        "random": "inverteddoublependulum_default.yaml",
        "sac": "inverteddoublependulum_sac.yaml",
        "td3": "inverteddoublependulum_td3.yaml",
    }

    @property
    def name(self) -> str:
        return "InvertedDoublePendulum-v5"

    @property
    def key(self) -> str:
        return "inverteddoublependulum"

    @property
    def solve_threshold(self) -> float | None:
        return 9100.0

    @property
    def default_episodes(self) -> int:
        return 500

    def make_env(
        self, env_config: Mapping[str, Any], render_mode: str | None
    ) -> InvertedPendulumEnv:
        return make_double_env_from_config({**env_config, "render_mode": render_mode})

    def agent_config(self, agent_config: Mapping[str, Any], env: ChallengeEnv) -> dict[str, Any]:
        """The agent's config with the environment's force bounds (±1), unless it sets its own."""
        return with_box_action_bounds(agent_config, env, self.name)
