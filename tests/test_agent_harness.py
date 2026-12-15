"""Shared test harness validating universal agent contracts across implementations."""

import numpy as np
import pytest

from rl_core.agents import (
    ActorCriticAgent,
    BaseAgent,
    ContinuousActorCriticAgent,
    ContinuousPPOAgent,
    ContinuousRandomAgent,
    DDPGAgent,
    DQNAgent,
    PPOAgent,
    RandomAgent,
    ReinforceAgent,
    SACAgent,
    TD3Agent,
)
from rl_core.agents.off_policy import OffPolicyAgent
from tests.agent_internals import policy_head_names, weights
from tests.helpers import torch_backend_cases

ALL_AGENTS: list[tuple[type[BaseAgent], dict[str, object]]] = [
    (RandomAgent, {"seed": 42}),
    (ReinforceAgent, {"seed": 42, "learning_rate": 0.001}),
    (ActorCriticAgent, {"seed": 42, "learning_rate": 0.001}),
    (PPOAgent, {"seed": 42, "learning_rate": 0.0003}),
    (
        DQNAgent,
        {"seed": 42, "learning_rate": 0.001, "batch_size": 2, "min_buffer_size": 2},
    ),
    (
        DQNAgent,
        {
            "seed": 42,
            "learning_rate": 0.001,
            "batch_size": 2,
            "min_buffer_size": 2,
            "double_q": True,
        },
    ),
    (
        DQNAgent,
        {
            "seed": 42,
            "learning_rate": 0.001,
            "batch_size": 2,
            "min_buffer_size": 2,
            "dueling": True,
        },
    ),
    (
        DQNAgent,
        {
            "seed": 42,
            "learning_rate": 0.001,
            "batch_size": 2,
            "min_buffer_size": 2,
            "dueling": True,
            "double_q": True,
        },
    ),
]

# What each agent's update reports: the names the trainer logs.
UPDATE_METRICS: dict[type[BaseAgent], set[str]] = {
    RandomAgent: set(),
    ReinforceAgent: {"policy_loss"},
    ActorCriticAgent: {"policy_loss", "value_loss", "entropy_bonus"},
    PPOAgent: {
        "policy_loss",
        "value_loss",
        "entropy_bonus",
        "clip_fraction",
        "rollout_steps",
        "anneal_fraction",
    },
    DQNAgent: {"loss", "epsilon", "mean_q"},
}

_FLAGS = ("dueling", "double_q")
# Settings that shape the network, so a checkpoint loads only into an agent built with them.
ARCHITECTURE_KEYS = ("dueling",)


def agent_id(agent_cls: type[BaseAgent], config: dict[str, object]) -> str:
    """A test id naming the agent, and the options switched on when one class is listed twice."""
    return "-".join([agent_cls.__name__, *(flag for flag in _FLAGS if config.get(flag))])


ALL_AGENT_IDS = [agent_id(cls, config) for cls, config in ALL_AGENTS]


@pytest.mark.parametrize("agent_cls,config", ALL_AGENTS, ids=ALL_AGENT_IDS)
def test_agent_select_action_contract(
    agent_cls: type[BaseAgent], config: dict[str, object]
) -> None:
    """Verify select_action returns a valid discrete action in both training and eval modes."""
    agent = agent_cls(observation_dim=4, action_dim=2, config=config)
    obs = np.array([0.05, -0.1, 0.02, 0.08])

    for training_mode in (True, False):
        action = agent.select_action(obs, training=training_mode)
        assert isinstance(action, (int, np.integer))
        assert 0 <= action < 2


@pytest.mark.parametrize("agent_cls,config", ALL_AGENTS, ids=ALL_AGENT_IDS)
def test_agent_update_batch_contract(agent_cls: type[BaseAgent], config: dict[str, object]) -> None:
    """Verify update accepts the unified batch with next_observations and dones."""
    rng = np.random.default_rng(0)
    n = 5
    batch = {
        "observations": rng.standard_normal((n, 4)),
        "actions": rng.integers(0, 2, size=n),
        "rewards": np.ones(n, dtype=np.float64),
        "next_observations": rng.standard_normal((n, 4)),
        "dones": np.array([False, False, False, False, True]),
    }

    metrics = agent_cls(observation_dim=4, action_dim=2, config=config).update(batch)
    assert set(metrics) == UPDATE_METRICS[agent_cls], (
        f"{agent_cls.__name__}.update should report {sorted(UPDATE_METRICS[agent_cls])}"
    )
    for name, value in metrics.items():
        assert isinstance(value, float) and np.isfinite(value), f"{name} should be a finite float"
    twin = agent_cls(observation_dim=4, action_dim=2, config=config).update(batch)
    assert twin == metrics, "The same seed and batch should report the same metrics"


@pytest.mark.parametrize("agent_cls,config", ALL_AGENTS, ids=ALL_AGENT_IDS)
def test_agent_save_load_roundtrip_contract(
    agent_cls: type[BaseAgent], config: dict[str, object], tmp_path
) -> None:
    """Verify save and load restore state losslessly and preserve greedy action selection."""
    agent = agent_cls(observation_dim=4, action_dim=2, config=config)
    obs = np.array([0.1, -0.2, 0.3, -0.4])

    checkpoint_path = str(tmp_path / f"{agent_cls.__name__}.pt")
    agent.save(checkpoint_path)

    architecture = {key: config[key] for key in ARCHITECTURE_KEYS if key in config}
    restored = agent_cls(observation_dim=4, action_dim=2, config=architecture)
    restored.load(checkpoint_path)

    # Deterministic evaluation check
    orig_action = agent.select_action(obs, training=False)
    restored_action = restored.select_action(obs, training=False)
    assert orig_action == restored_action


@pytest.mark.parametrize("agent_cls,config", ALL_AGENTS, ids=ALL_AGENT_IDS)
def test_agent_dimension_validation(agent_cls: type[BaseAgent], config: dict[str, object]) -> None:
    """Verify non-positive observation_dim or action_dim is rejected."""
    if agent_cls is RandomAgent:
        # RandomAgent does not perform network dimension checks
        return

    with pytest.raises(ValueError):
        agent_cls(observation_dim=0, action_dim=2, config=config)

    with pytest.raises(ValueError):
        agent_cls(observation_dim=4, action_dim=-1, config=config)


# ---------------------------------------------------------------------------
# Continuous-action agents: float action vectors inside the bounds
# ---------------------------------------------------------------------------

OBS_DIM, ACT_DIM = 3, 2
CONTINUOUS_AGENTS: list[tuple[type[BaseAgent], dict[str, object]]] = [
    (ContinuousRandomAgent, {"seed": 42}),
    (ContinuousActorCriticAgent, {"seed": 42}),
    (ContinuousPPOAgent, {"seed": 42}),
    (DDPGAgent, {"seed": 42, "batch_size": 2, "learning_starts": 0}),
    (TD3Agent, {"seed": 42, "batch_size": 2, "learning_starts": 0}),
    (SACAgent, {"seed": 42, "batch_size": 2, "learning_starts": 0}),
]
# The PyTorch backend, where it is installed.
CONTINUOUS_AGENTS += torch_backend_cases({"seed": 42, "batch_size": 2, "learning_starts": 0})


@pytest.mark.parametrize("agent_cls,config", CONTINUOUS_AGENTS)
def test_continuous_select_action_contract(
    agent_cls: type[BaseAgent], config: dict[str, object]
) -> None:
    """A continuous agent returns a float vector of length action_dim inside its bounds."""
    agent = agent_cls(observation_dim=OBS_DIM, action_dim=ACT_DIM, config=config)
    obs = np.array([0.3, -0.2, 0.1])
    for training_mode in (True, False):
        action = agent.select_action(obs, training=training_mode)
        assert isinstance(action, np.ndarray) and action.shape == (ACT_DIM,)
        assert np.issubdtype(action.dtype, np.floating)
        if not training_mode or issubclass(agent_cls, (ContinuousRandomAgent, OffPolicyAgent)):
            # Gaussian agents train on the unclipped sample; the wrapper clips what it applies.
            assert np.all(action >= -1.0) and np.all(action <= 1.0)


@pytest.mark.parametrize("agent_cls,config", CONTINUOUS_AGENTS)
def test_continuous_update_batch_contract(
    agent_cls: type[BaseAgent], config: dict[str, object]
) -> None:
    """update accepts the trainer's batch: float (T, A) actions, dones and terminated."""
    agent = agent_cls(observation_dim=OBS_DIM, action_dim=ACT_DIM, config=config)
    rng = np.random.default_rng(0)
    n = 5
    batch = {
        "observations": rng.standard_normal((n, OBS_DIM)),
        "actions": rng.uniform(-1.0, 1.0, size=(n, ACT_DIM)).astype(np.float32),
        "rewards": -np.ones(n, dtype=np.float64),
        "next_observations": rng.standard_normal((n, OBS_DIM)),
        "dones": np.array([False] * (n - 1) + [True]),
        "terminated": np.zeros(n, dtype=bool),
    }
    metrics = agent.update(batch)
    assert isinstance(metrics, dict)
    for name, value in metrics.items():
        assert isinstance(name, str)
        assert isinstance(value, (float, int, np.floating, np.integer)) and np.isfinite(value)


@pytest.mark.parametrize("agent_cls,config", CONTINUOUS_AGENTS)
def test_continuous_save_load_roundtrip_contract(
    agent_cls: type[BaseAgent], config: dict[str, object], tmp_path
) -> None:
    """A checkpoint loaded into a fresh agent built with default settings acts the same."""
    agent = agent_cls(observation_dim=OBS_DIM, action_dim=ACT_DIM, config=config)
    path = str(tmp_path / f"{agent_cls.__name__}.pt")
    agent.save(path)
    restored = agent_cls(observation_dim=OBS_DIM, action_dim=ACT_DIM, config={})
    restored.load(path)
    obs = np.array([0.1, -0.2, 0.3])
    if agent_cls is not ContinuousRandomAgent:  # its action is random even when evaluating
        np.testing.assert_array_equal(
            agent.select_action(obs, training=False), restored.select_action(obs, training=False)
        )


@pytest.mark.parametrize("agent_cls,config", CONTINUOUS_AGENTS)
def test_continuous_dimension_validation(
    agent_cls: type[BaseAgent], config: dict[str, object]
) -> None:
    with pytest.raises(ValueError):
        agent_cls(observation_dim=0, action_dim=ACT_DIM, config=config)
    with pytest.raises(ValueError):
        agent_cls(observation_dim=OBS_DIM, action_dim=-1, config=config)


@pytest.mark.parametrize(
    "agent_cls,config",
    ALL_AGENTS + CONTINUOUS_AGENTS,
    ids=[f"{cls.__name__}-{i}" for i, (cls, _) in enumerate(ALL_AGENTS + CONTINUOUS_AGENTS)],
)
def test_end_episode_is_safe_for_every_agent(agent_cls: type[BaseAgent], config: dict[str, object]):
    """The Trainer calls end_episode after every training episode: every agent accepts it, and it
    changes no greedy action."""
    dims = (OBS_DIM, ACT_DIM) if (agent_cls, config) in CONTINUOUS_AGENTS else (4, 2)
    agent = agent_cls(observation_dim=dims[0], action_dim=dims[1], config=config)
    obs = np.linspace(-0.3, 0.3, dims[0])
    if agent_cls not in (RandomAgent, ContinuousRandomAgent):
        before = agent.select_action(obs, training=False)
    assert agent.end_episode() is None
    if agent_cls not in (RandomAgent, ContinuousRandomAgent):
        np.testing.assert_array_equal(agent.select_action(obs, training=False), before)


def _accepts_masks(agent: BaseAgent) -> bool:
    return type(agent).select_masked_action is not BaseAgent.select_masked_action


@pytest.mark.parametrize("agent_cls,config", ALL_AGENTS, ids=ALL_AGENT_IDS)
def test_an_agent_that_acts_with_masks_learns_nothing_about_an_illegal_action(
    agent_cls: type[BaseAgent], config: dict[str, object]
) -> None:
    """Masked acting and masked learning go together: an agent that takes masks, updated on steps
    where action 2 was never legal, must leave every weight that feeds action 2's output alone.
    An agent that cannot learn with masks must refuse them when acting."""
    agent = agent_cls(observation_dim=4, action_dim=3, config=config)
    mask = np.array([True, True, False])
    obs = np.array([0.05, -0.1, 0.02, 0.08])
    if not _accepts_masks(agent):
        with pytest.raises(ValueError, match=agent_cls.__name__):
            agent.select_masked_action(obs, mask)
        return

    for training in (True, False):
        assert agent.select_masked_action(obs, mask, training) in (0, 1), "only a legal action"
    rng = np.random.default_rng(0)
    n = 6
    masks = np.tile(mask, (n, 1))
    batch = {
        "observations": rng.standard_normal((n, 4)),
        "actions": rng.integers(0, 2, size=n),
        "rewards": rng.uniform(-1.0, 2.0, size=n),
        "next_observations": rng.standard_normal((n, 4)),
        "dones": np.arange(n) == n - 1,
        "terminated": np.arange(n) == n - 1,
        "action_masks": masks,
        "next_action_masks": masks,
    }
    if agent_cls is RandomAgent:
        assert agent.update(batch) == {}
        return
    names = policy_head_names(agent)
    before = {name: weights(agent)[name].copy() for name in names}
    agent.update(batch)
    if config.get("dueling"):
        # Q = V + A − mean_a A couples every advantage column through the mean, so the illegal
        # column legitimately moves. What matters is that its Q-value is never used:
        # tests/test_masked_dqn.py::test_an_illegal_q_value_never_reaches_a_target_or_an_action.
        return
    after = weights(agent)
    weight, bias = names
    np.testing.assert_array_equal(
        after[weight][:, 2], before[weight][:, 2], err_msg="the illegal action's weights moved"
    )
    assert after[bias][2] == before[bias][2], "the illegal action's bias moved"
    assert not np.array_equal(after[weight][:, :2], before[weight][:, :2]), (
        "the legal actions' weights should have trained"
    )
