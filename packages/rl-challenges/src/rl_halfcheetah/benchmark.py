"""HalfCheetah-v5 benchmark challenge implementation."""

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
from rl_halfcheetah.environments import HalfCheetahEnv, make_env_from_config


@register_challenge
class HalfCheetahChallenge(BenchmarkChallenge):
    """HalfCheetah-v5: run forward on two legs with six joint torques (needs MuJoCo)."""

    AGENT_CLASSES: ClassVar[dict[str, type[BaseAgent]]] = {
        "random": ContinuousRandomAgent,
        "sac": SACAgent,
        "td3": TD3Agent,
    }
    CONFIG_MAP: ClassVar[dict[str, str]] = {
        "random": "halfcheetah_default.yaml",
        "sac": "halfcheetah_sac.yaml",
        "td3": "halfcheetah_td3.yaml",
    }

    @property
    def name(self) -> str:
        return "HalfCheetah-v5"

    @property
    def key(self) -> str:
        return "halfcheetah"

    @property
    def solve_threshold(self) -> float | None:
        return 4800.0

    @property
    def default_episodes(self) -> int:
        return 1000

    def make_env(self, env_config: Mapping[str, Any], render_mode: str | None) -> HalfCheetahEnv:
        return make_env_from_config({**env_config, "render_mode": render_mode})

    def agent_config(self, agent_config: Mapping[str, Any], env: ChallengeEnv) -> dict[str, Any]:
        """The agent's config with the environment's torque bounds (±1), unless it sets its own."""
        return with_box_action_bounds(agent_config, env, self.name)
