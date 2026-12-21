"""Reacher-v5 benchmark challenge implementation."""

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
from rl_reacher.environments import ReacherEnv, make_env_from_config


@register_challenge
class ReacherChallenge(BenchmarkChallenge):
    """Reacher-v5: bring a two-joint arm's fingertip to a target (needs MuJoCo)."""

    AGENT_CLASSES: ClassVar[dict[str, type[BaseAgent]]] = {
        "random": ContinuousRandomAgent,
        "sac": SACAgent,
        "td3": TD3Agent,
    }
    CONFIG_MAP: ClassVar[dict[str, str]] = {
        "random": "reacher_default.yaml",
        "sac": "reacher_sac.yaml",
        "td3": "reacher_td3.yaml",
    }

    @property
    def name(self) -> str:
        return "Reacher-v5"

    @property
    def key(self) -> str:
        return "reacher"

    @property
    def solve_threshold(self) -> float | None:
        # Not Gymnasium's -3.75: the reward charges for torque, and the 100-episode training average
        # includes exploration, whose noise of 0.1 alone costs a TD3 episode 1.0 (2 torques x 0.01
        # x 50 steps) (the maintainer's decision, 2026-12-20).
        return -5.0

    @property
    def default_episodes(self) -> int:
        return 3000

    def make_env(self, env_config: Mapping[str, Any], render_mode: str | None) -> ReacherEnv:
        return make_env_from_config({**env_config, "render_mode": render_mode})

    def agent_config(self, agent_config: Mapping[str, Any], env: ChallengeEnv) -> dict[str, Any]:
        """The agent's config with the environment's torque bounds (±1), unless it sets its own."""
        return with_box_action_bounds(agent_config, env, self.name)
