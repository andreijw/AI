"""The one place an agent test may touch an agent's private state.

Behaviour tests assert through ``select_action``, the metrics ``update`` returns and ``save``/``load``.
Tests that check the maths directly (gradient checks, losses worked out by hand, an update replayed
against an independent reference) also need the weights, the forward pass and the loss-and-gradient
methods. They reach them only through the functions here, so a refactor that renames an attribute
changes this file and no test. ``tests/test_source_conventions.py`` holds the migrated test files to
that (CHANGELOG.md, 2026-10-20).

Weights are keyed by the names the agent's checkpoint uses (``W1``, ``b1``, ``W2`` … for REINFORCE;
``W1``, ``b1``, ``W_pi``, ``b_pi``, ``W_v``, ``b_v`` for the discrete actor-critic agents; ``W1``, ``b1``,
``W_mu``, ``b_mu``, ``log_std``, ``W_v``, ``b_v`` for the Gaussian ones; ``W1`` … ``b2`` and
``target_W1`` … ``target_b2`` for DQN, plus ``W1_value`` … ``b2_value`` and their targets for a
dueling DQN; ``actor_W0``, ``critic_b1``, ``target_actor_W0`` … for DDPG; SAC's networks the same way,
plus its log temperature ``log_ent_coef_value``).
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from typing import Any

import numpy as np

from rl_core.agents import (
    ActorCriticAgent,
    ContinuousActorCriticAgent,
    ContinuousPPOAgent,
    DDPGAgent,
    DQNAgent,
    PPOAgent,
    ReinforceAgent,
    SACAgent,
    TD3Agent,
)
from rl_core.agents.actor_critic_base import ActorCriticBase
from rl_core.agents.continuous_actor_critic import ContinuousActorCriticBase
from rl_core.agents.off_policy import OffPolicyAgent
from rl_core.agents.optim import Optimizer

# ---------------------------------------------------------------------------
# Policy-gradient family: ReinforceAgent, ActorCriticAgent, PPOAgent (softmax policies) and
# ContinuousActorCriticAgent, ContinuousPPOAgent (Gaussian policies)
# ---------------------------------------------------------------------------

type PolicyAgent = ReinforceAgent | ActorCriticBase | ContinuousActorCriticBase
type LearningAgent = PolicyAgent | DQNAgent | OffPolicyAgent
type DiscretePolicyAgent = ReinforceAgent | ActorCriticBase
type CriticAgent = ActorCriticBase | ContinuousActorCriticBase
type AnyPPOAgent = PPOAgent | ContinuousPPOAgent

REINFORCE_WEIGHTS = ("W1", "b1", "W2", "b2")
ACTOR_CRITIC_WEIGHTS = ("W1", "b1", "W_pi", "b_pi", "W_v", "b_v")
GAUSSIAN_WEIGHTS = ("W1", "b1", "W_mu", "b_mu", "log_std", "W_v", "b_v")
DQN_ONLINE_WEIGHTS = ("W1", "b1", "W2", "b2")
DQN_VALUE_STREAM = ("W1_value", "b1_value", "W2_value", "b2_value")  # with ``dueling`` only
_FLOAT_WEIGHTS = {"b_v"}  # stored as a Python float, not an array


def dqn_online_weights(agent: DQNAgent) -> tuple[str, ...]:
    """DQN's online-network weight names: the value stream's too when ``dueling`` is on."""
    return (*DQN_ONLINE_WEIGHTS, *DQN_VALUE_STREAM) if agent.dueling else DQN_ONLINE_WEIGHTS


def weight_names(agent: LearningAgent) -> tuple[str, ...]:
    """The agent's weight names, in checkpoint order."""
    if isinstance(agent, ReinforceAgent):
        return REINFORCE_WEIGHTS
    if isinstance(agent, ContinuousActorCriticBase):
        return GAUSSIAN_WEIGHTS
    if isinstance(agent, DQNAgent):
        online = dqn_online_weights(agent)
        return (*online, *(f"target_{name}" for name in online))
    if isinstance(agent, OffPolicyAgent):
        return tuple(
            f"{net}_{name}" for net, params in off_policy_networks(agent).items() for name in params
        )
    return ACTOR_CRITIC_WEIGHTS


def _off_policy_slot(agent: OffPolicyAgent, name: str) -> tuple[dict[str, np.ndarray], str]:
    """The parameter group and key that hold DDPG, TD3 or SAC weight ``name``
    (``target_actor_W0``, ``critic_2_b1``, ``log_ent_coef_value`` …): the group's name, then the
    parameter's (``W0``, ``b1``, ``value``)."""
    net, _, key = name.rpartition("_")
    networks = off_policy_networks(agent)
    if net not in networks or key not in networks[net]:
        raise KeyError(name)
    return networks[net], key


def _read(agent: LearningAgent, name: str) -> Any:
    if isinstance(agent, OffPolicyAgent):
        params, key = _off_policy_slot(agent, name)
        return params[key]
    return getattr(agent, f"_{name}")


def _write(agent: LearningAgent, name: str, value: Any) -> None:
    if isinstance(agent, OffPolicyAgent):
        params, key = _off_policy_slot(agent, name)
        params[key] = value
    else:
        setattr(agent, f"_{name}", value)


def weights(agent: LearningAgent) -> dict[str, np.ndarray]:
    """A float64 copy of every weight, by name; ``b_v`` comes back as a 0-d array."""
    return {
        name: np.array(_read(agent, name), dtype=np.float64, copy=True)
        for name in weight_names(agent)
    }


def live_weights(agent: LearningAgent) -> dict[str, Any]:
    """The weights themselves, not copies, by name: for checks of memory sharing (a target
    network must not alias the online one). Use :func:`weights` to compare values."""
    return {name: _read(agent, name) for name in weight_names(agent)}


def set_weights(agent: LearningAgent, **arrays: Any) -> None:
    """
    Overwrite named weights, for a test that needs a specific weight state.

    Raises:
        KeyError: For a name the agent has no weight of.
        ValueError: For a value whose shape differs from the weight it replaces.
    """
    names = weight_names(agent)
    for name, value in arrays.items():
        if name not in names:
            raise KeyError(f"{type(agent).__name__} has no weight {name!r}; it has {names}")
        if name in _FLOAT_WEIGHTS:
            if np.shape(value) != ():
                raise ValueError(f"{name} is a scalar, got shape {np.shape(value)}")
            _write(agent, name, float(value))
            continue
        current = _read(agent, name)
        replacement = np.array(value, dtype=np.float64, copy=True)
        if replacement.shape != current.shape:
            raise ValueError(f"{name} has shape {current.shape}, got {replacement.shape}")
        _write(agent, name, replacement)
    if hasattr(agent, "_push_to_device"):  # another backend: its device holds the live weights
        agent._push_to_device()


def assert_same_weights(actual: Any, expected: Any, rtol: float = 1e-12) -> None:
    """Assert two agents hold the same weights, to ``rtol`` (plus 1e-15 absolute for zeros);
    ``rtol=0`` asks for bit-identical weights."""
    got, want = weights(actual), weights(expected)
    assert got.keys() == want.keys(), "The agents have different weights."
    atol = 0.0 if rtol == 0.0 else 1e-15
    for name in want:
        np.testing.assert_allclose(
            got[name], want[name], rtol=rtol, atol=atol, equal_nan=False, err_msg=f"{name} differs."
        )


def assert_weights_unchanged(agent: Any, before: dict[str, np.ndarray], when: str = "") -> None:
    """Assert every weight equals ``before`` (from :func:`weights`) exactly."""
    after = weights(agent)
    assert after.keys() == before.keys()
    for name in before:
        np.testing.assert_array_equal(after[name], before[name], err_msg=f"{name} moved {when}.")


def set_constant_critic(agent: CriticAgent, value: float) -> None:
    """Make the critic return ``value`` for every state: zero its output weights, set its bias."""
    set_weights(agent, W_v=np.zeros_like(weights(agent)["W_v"]), b_v=value)


def gradient_check_parameters(
    agent: PolicyAgent | DQNAgent,
) -> tuple[dict[str, np.ndarray], Callable[[], None]]:
    """
    The live weight arrays for ``tests.helpers.assert_gradients_match``, and a ``sync`` function.

    For DQN these are the online network's (its target network gets no gradient). ``b_v`` is a
    Python float, which cannot be perturbed in place, so a one-element array stands in for it.
    The loss closure calls ``sync()`` first to copy that array back onto the agent. DDPG's
    networks are already dicts of live arrays: see :func:`off_policy_networks`.
    """
    names = dqn_online_weights(agent) if isinstance(agent, DQNAgent) else weight_names(agent)
    boxed = {name: np.array([getattr(agent, f"_{name}")]) for name in _FLOAT_WEIGHTS & set(names)}
    params = {name: boxed.get(name, getattr(agent, f"_{name}")) for name in names}

    def sync() -> None:
        for name, box in boxed.items():
            setattr(agent, f"_{name}", float(box[0]))

    return params, sync


def boxed_gradients(grads: dict[str, Any]) -> dict[str, np.ndarray]:
    """Gradients shaped like :func:`gradient_check_parameters`: a float's becomes a 1-element array."""
    return {name: np.atleast_1d(np.asarray(g, dtype=np.float64)) for name, g in grads.items()}


def probabilities(
    agent: DiscretePolicyAgent, observation: np.ndarray, action_mask: np.ndarray | None = None
) -> np.ndarray:
    """The policy's action probabilities for one observation, over the legal actions of
    ``action_mask`` when one is given."""
    if isinstance(agent, ReinforceAgent):
        return agent._policy(observation, action_mask)[0]
    return agent._forward(observation, action_mask)[0]


def hidden_activations(agent: PolicyAgent, observation: np.ndarray) -> np.ndarray:
    """The trunk's ReLU output for one observation."""
    if isinstance(agent, ReinforceAgent):
        return agent._policy(observation)[1]
    if isinstance(agent, ContinuousActorCriticBase):
        return agent._forward(observation)[3]
    return agent._forward(observation)[2]


def state_value(agent: CriticAgent, observation: np.ndarray) -> Any:
    """The critic's V(s), as the forward pass returns it (not converted): a float for one
    observation, and for a Gaussian agent an array for a batch."""
    if isinstance(agent, ContinuousActorCriticBase):
        return agent._forward(observation)[2]
    return agent._forward(observation)[1]


def gaussian_forward(
    agent: ContinuousActorCriticBase, states: np.ndarray
) -> tuple[np.ndarray, np.ndarray, Any, np.ndarray]:
    """``(mean, log_std, value, hidden activations)`` for one state or a batch."""
    return agent._forward(states)


def log_prob(
    agent: ContinuousActorCriticBase, actions: np.ndarray, mu: np.ndarray, log_std: np.ndarray
) -> np.ndarray:
    """The Gaussian log-density of ``actions``, summed over action dimensions."""
    return agent._log_prob(actions, mu, log_std)


def chunk_targets(
    agent: ContinuousActorCriticAgent,
    states: np.ndarray,
    rewards: np.ndarray,
    bootstrap_obs: np.ndarray | None,
    terminal: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """The continuous Actor-Critic's ``(advantages, returns)`` for one n-step chunk."""
    return agent._chunk_targets(states, rewards, bootstrap_obs, terminal)


def rollout_targets(
    agent: ContinuousPPOAgent, states: np.ndarray, rewards: np.ndarray, dones: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Continuous PPO's ``(advantages, returns)`` for a rollout, before normalising."""
    return agent._rollout_targets(states, rewards, dones)


def forward_batch(
    agent: ActorCriticBase, observations: np.ndarray, action_masks: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(probabilities, values, hidden activations)`` for a batch of observations, the
    probabilities over each row's legal actions when ``action_masks`` (B, A) is given."""
    return agent._forward_batch(observations, action_masks)


def loss_and_grads(
    agent: ReinforceAgent | ActorCriticAgent | ContinuousActorCriticAgent | DQNAgent,
    observations: np.ndarray,
    actions: np.ndarray,
    returns: np.ndarray,
    advantages: np.ndarray | None = None,
    action_masks: np.ndarray | None = None,
) -> tuple[Any, dict[str, Any]]:
    """
    One episode's loss and gradients, summed over steps, with nothing applied.

    For REINFORCE ``returns`` are the return weights it scales log-probabilities by and the loss
    is a float; for the actor-critic agents the loss is a dict of components and ``advantages``
    are optional. For DQN ``returns`` are the TD targets of one mini-batch, held constant.
    ``action_masks`` (T, A), for the discrete policy agents, are each step's legal actions.
    """
    if isinstance(agent, DQNAgent):
        if advantages is not None or action_masks is not None:
            raise TypeError("DQN takes no advantages or action masks")
        return agent._loss_and_grads(observations, actions, returns)
    if isinstance(agent, ReinforceAgent):
        if advantages is not None:
            raise TypeError("REINFORCE takes no advantages")
        return agent._loss_and_grads(observations, actions, returns, action_masks)
    if isinstance(agent, ActorCriticAgent):
        return agent._loss_and_grads(observations, actions, returns, advantages, action_masks)
    if action_masks is not None:
        raise TypeError("a continuous agent takes no action masks")
    return agent._loss_and_grads(observations, actions, returns, advantages)


def ppo_minibatch_loss_and_grads(
    agent: AnyPPOAgent,
    observations: np.ndarray,
    actions: np.ndarray,
    returns: np.ndarray,
    advantages: np.ndarray,
    old_log_probs: np.ndarray,
    clip_epsilon: float | None = None,
    action_masks: np.ndarray | None = None,
) -> tuple[Any, ...]:
    """PPO's mean loss components and gradients for one mini-batch; the discrete agent also
    returns its clipped-step count and takes ``action_masks`` (B, A)."""
    if isinstance(agent, PPOAgent):
        return agent._minibatch_loss_and_grads(
            observations, actions, returns, advantages, old_log_probs, clip_epsilon, action_masks
        )
    if action_masks is not None:
        raise TypeError("continuous PPO takes no action masks")
    return agent._minibatch_loss_and_grads(
        observations, actions, returns, advantages, old_log_probs, clip_epsilon
    )


def adam_step(agent: ContinuousActorCriticBase, grads: dict[str, Any], lr: float) -> None:
    """Apply one step of a Gaussian agent's own Adam to its weights."""
    agent._adam_step(grads, lr)


def _spy_on(monkeypatch: Any, agent: Any, method: str, spy: Callable) -> None:
    original = getattr(agent, method)
    monkeypatch.setattr(agent, method, lambda *a, **kw: spy(original, *a, **kw))


def spy_on_ppo_minibatches(monkeypatch: Any, agent: AnyPPOAgent, spy: Callable) -> None:
    """Replace the agent's mini-batch loss with ``spy(original, *args, **kwargs)`` for one test."""
    _spy_on(monkeypatch, agent, "_minibatch_loss_and_grads", spy)


def spy_on_adam_step(monkeypatch: Any, agent: ContinuousActorCriticBase, spy: Callable) -> None:
    """Replace a Gaussian agent's Adam step with ``spy(original, grads, lr)`` for one test."""
    _spy_on(monkeypatch, agent, "_adam_step", spy)


def spy_on_chunk_targets(
    monkeypatch: Any, agent: ContinuousActorCriticAgent, spy: Callable
) -> None:
    """Replace the continuous Actor-Critic's chunk targets with
    ``spy(original, states, rewards, bootstrap_obs, terminal)`` for one test."""
    _spy_on(monkeypatch, agent, "_chunk_targets", spy)


def spy_on_loss_and_grads(
    monkeypatch: Any, agent: ActorCriticAgent | ContinuousActorCriticAgent, spy: Callable
) -> None:
    """Replace the agent's loss with ``spy(original, states, actions, returns, advantages=None)``."""
    _spy_on(monkeypatch, agent, "_loss_and_grads", spy)


def ppo_rollout_episode(
    agent: AnyPPOAgent, batch: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """One episode as PPO stores it in its rollout: ``(observations, actions, rewards, dones)``;
    its action masks, if any, are left out (see :func:`ppo_rollout_masks`)."""
    part = agent._rollout_episode(batch)
    return None if part is None else (part.observations, part.actions, part.rewards, part.dones)


def ppo_rollout_masks(agent: PPOAgent, batch: dict[str, Any]) -> np.ndarray | None:
    """The action masks PPO stores with one episode, or None."""
    part = agent._rollout_episode(batch)
    return None if part is None else part.action_masks


def optimizer(agent: PolicyAgent | DQNAgent) -> Optimizer | None:
    """The agent's optimizer, or None with plain SGD and no clip."""
    return agent._optimizer


def shuffle_generator(agent: AnyPPOAgent | ContinuousActorCriticAgent) -> np.random.Generator:
    """A copy of the agent's mini-batch shuffle generator in its current state."""
    return copy.deepcopy(agent._shuffle_rng)


def replace_shuffle_generator(
    agent: AnyPPOAgent | ContinuousActorCriticAgent, generator: np.random.Generator
) -> None:
    """Make the agent shuffle mini-batches with ``generator`` from now on."""
    agent._shuffle_rng = generator


# ---------------------------------------------------------------------------
# Value-based and off-policy agents: DQNAgent, DDPGAgent
# ---------------------------------------------------------------------------


def _counter_names(agent: DQNAgent | DDPGAgent) -> tuple[str, ...]:
    if isinstance(agent, DQNAgent):
        return ("update_counter", "exploration_step", "steps_trained")
    return ("training_actions", "gradient_steps")


def counters(agent: DQNAgent | DDPGAgent) -> dict[str, int]:
    """The counters the agent checkpoints, by checkpoint name: DQN's target-sync counter, exploration
    step and transitions trained (its learning-rate decay), DDPG's training actions and gradient steps."""
    return {name: int(getattr(agent, f"_{name}")) for name in _counter_names(agent)}


def set_counters(agent: DQNAgent | DDPGAgent, **values: int) -> None:
    """Overwrite named counters (see :func:`counters`)."""
    for name, value in values.items():
        if name not in _counter_names(agent):
            raise KeyError(f"{type(agent).__name__} has no counter {name!r}")
        setattr(agent, f"_{name}", int(value))


def exploration_generator(agent: DQNAgent | DDPGAgent) -> np.random.Generator:
    """A copy of the generator the agent explores with, in its current state."""
    return copy.deepcopy(agent._explore_rng)


def replay_generator(agent: DQNAgent | DDPGAgent) -> np.random.Generator:
    """A copy of the replay buffer's sampling generator in its current state."""
    return copy.deepcopy(agent.replay_buffer._rng)


def q_values(agent: DQNAgent, observations: np.ndarray, target: bool = False) -> np.ndarray:
    """DQN's Q-values from the online network, or from the target network with ``target``."""
    return agent._forward_q(observations, target=target)[0]


def bellman_targets(
    agent: DQNAgent | DDPGAgent,
    rewards: np.ndarray,
    next_obs: np.ndarray,
    ends: np.ndarray,
    next_action_masks: np.ndarray | None = None,
) -> np.ndarray:
    """TD targets from the target network(s); ``ends`` stops the bootstrap (DQN's ``dones``,
    DDPG's ``terminated``). ``next_action_masks`` (DQN only) are the next states' legal actions."""
    if isinstance(agent, DQNAgent):
        return agent._compute_bellman_targets(rewards, next_obs, ends, next_action_masks)
    if next_action_masks is not None:
        raise TypeError(f"{type(agent).__name__} takes no action masks")
    return agent._bellman_targets(rewards, next_obs, ends)


def spy_on_q_values(monkeypatch: Any, agent: DQNAgent, spy: Callable) -> None:
    """Replace DQN's forward pass with ``spy(original, observations, target=...)`` for one test:
    every Q-value the agent reads, in acting and in its targets, goes through it."""
    _spy_on(monkeypatch, agent, "_forward_q", spy)


def apply_gradients(agent: DQNAgent, grads: dict[str, np.ndarray]) -> None:
    """One optimizer step on DQN's online network, as ``update`` takes it."""
    agent._apply_gradients(grads)


def off_policy_networks(agent: OffPolicyAgent) -> dict[str, dict[str, np.ndarray]]:
    """Every parameter group of a replay-buffer agent as live parameter dicts, by checkpoint name:
    DDPG's ``actor``, ``critic``, ``target_actor``, ``target_critic``; TD3's and SAC's second
    critic and its target; SAC's ``log_ent_coef``. A gradient check perturbs them in place; a test
    may write a layer. A PyTorch-backend agent first copies everything from its device (it copies
    only the actor after an update)."""
    sync = getattr(agent, "_sync_numpy", None)
    if sync is not None:
        sync()
    return agent._networks()


def actor_forward(
    agent: DDPGAgent, observations: np.ndarray, params: dict[str, np.ndarray] | None = None
) -> tuple[np.ndarray, np.ndarray, Any]:
    """``(mu, tanh output, cache)`` of the actor, or of ``params`` laid out like it."""
    actor = off_policy_networks(agent)["actor"] if params is None else params
    return agent._actor_forward(observations, actor)


def critic_forward(
    agent: DDPGAgent,
    observations: np.ndarray,
    actions: np.ndarray,
    params: dict[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, Any]:
    """``(Q, cache)`` of the critic, or of ``params`` laid out like it."""
    critic = off_policy_networks(agent)["critic"] if params is None else params
    return agent._critic_forward(observations, actions, critic)


def critic_loss_and_grads(
    agent: DDPGAgent,
    observations: np.ndarray,
    actions: np.ndarray,
    targets: np.ndarray,
    params: dict[str, np.ndarray] | None = None,
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """DDPG's critic loss and gradients for one mini-batch, targets held constant, for the critic
    or ``params`` laid out like it (TD3's second critic)."""
    return agent._critic_loss_and_grads(observations, actions, targets, params)


def critic_step(
    agent: OffPolicyAgent, observations: np.ndarray, actions: np.ndarray, targets: np.ndarray
) -> dict[str, float]:
    """One Adam step for every critic towards ``targets``, as a gradient step takes it; returns
    the critic metrics."""
    return agent._critic_step(observations, actions, targets)


def target_actions(agent: TD3Agent, next_obs: np.ndarray, noise: np.ndarray) -> np.ndarray:
    """TD3's smoothed target actions for ``next_obs`` with the given clipped target noise."""
    return agent._target_actions(next_obs, noise)


def td3_targets(
    agent: TD3Agent,
    rewards: np.ndarray,
    next_obs: np.ndarray,
    terminated: np.ndarray,
    noise: np.ndarray,
) -> np.ndarray:
    """TD3's TD targets: the smaller of the two target critics at the smoothed target action."""
    return agent._td3_targets(rewards, next_obs, terminated, noise)


def draw_target_noise(agent: TD3Agent, batch_size: int) -> np.ndarray:
    """One step's clipped target-policy noise, drawn as update draws it."""
    return agent._draw_target_noise(batch_size)


def target_noise_generator(agent: TD3Agent) -> np.random.Generator:
    """The generator TD3 draws its target-policy noise from."""
    return agent._target_noise_rng


def actor_loss_and_grads(
    agent: DDPGAgent, observations: np.ndarray
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """DDPG's actor loss and gradients for one mini-batch, the critic held constant."""
    return agent._actor_loss_and_grads(observations)


def polyak_update(agent: DDPGAgent) -> None:
    """Move DDPG's target networks a fraction ``tau`` towards the online ones."""
    agent._polyak()


def make_constant(params: dict[str, np.ndarray], value: Any) -> None:
    """Make an MLP's parameter dict output ``value`` (a number, or one per output) for every input:
    zero every weight and bias, then set the last bias to ``value``."""
    for name in params:
        params[name][...] = 0.0
    last = max(int(name[1:]) for name in params)
    params[f"b{last}"][...] = value


# ---------------------------------------------------------------------------
# SAC (tests/test_sac_agent.py)
# ---------------------------------------------------------------------------


def sac_policy(agent: SACAgent, observations: np.ndarray, eps: np.ndarray) -> Any:
    """SAC's squashed Gaussian sample for ``observations`` (B, O) with the given standard normal
    noise ``eps`` (B, A): ``mean``, ``log_std_raw``, ``log_std``, ``pre_tanh``, ``squashed``,
    ``action``, ``log_prob`` (B,) and the actor's forward ``cache``."""
    return agent._policy(observations, eps)


def sac_actor_loss_and_grads(
    agent: SACAgent, observations: np.ndarray, eps: np.ndarray, alpha: float
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """SAC's actor loss ``mean(alpha log pi - min(Q1, Q2))`` and its gradients for the actor, with
    the noise, the temperature and both critics held constant."""
    return agent._actor_loss_and_grads(observations, eps, alpha)


def soft_targets(
    agent: SACAgent,
    rewards: np.ndarray,
    next_obs: np.ndarray,
    terminated: np.ndarray,
    eps_next: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """SAC's TD targets: the smaller target critic at the online actor's next action, minus
    ``alpha`` times its log-probability, with the given next-state noise."""
    return agent._soft_targets(rewards, next_obs, terminated, eps_next, alpha)


def ent_coef_loss_and_grads(
    agent: SACAgent, log_prob: np.ndarray
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """SAC's temperature loss and its gradient for ``log_ent_coef``, ``log_prob`` held constant."""
    return agent._ent_coef_loss_and_grads(log_prob)


def policy_noise_generator(agent: SACAgent) -> np.random.Generator:
    """The generator SAC draws its update's policy noise from (the live one)."""
    return agent._policy_noise_rng


# ---------------------------------------------------------------------------
# The PyTorch backends (tests/test_torch_backends.py; needs PyTorch)
# ---------------------------------------------------------------------------


def device_arrays(agent: DDPGAgent) -> dict[str, np.ndarray]:
    """What a PyTorch-backend agent holds on its device, as float64 arrays keyed as its checkpoint
    keys them: every network (``critic_2_W0`` …) and every Adam state (``critic_adam_m_W0`` …)."""
    arrays = {
        f"{net}_{name}": tensor.detach().cpu().numpy().astype(np.float64)
        for net, params in agent._nets.items()  # type: ignore[attr-defined]
        for name, tensor in params.items()
    }
    for net in agent._optimizers:  # type: ignore[attr-defined]
        adam = agent._adam_arrays(net)  # type: ignore[attr-defined]
        arrays.update({f"{net}_adam_{key}": value for key, value in adam.items()})
    return arrays


# What a PyTorch backend still runs of its NumPy agent, each with why. Anything else a NumPy agent
# class defines is training maths, which would train the NumPy mirror that the device then
# overwrites. Adding an entry silences test_every_numpy_training_method_is_overridden_or_stubbed for
# that member, so a pull request that adds one says why in its description.
_SHARED_WITH_TORCH_BACKEND = frozenset(
    {
        "_validate",  # config checks run before any network exists
        "_check_class_constants",  # class-level declarations, checked once per class
        "_build_networks",  # NumPy weights are built first, then copied to the device
        "_networks",  # names the NumPy mirror's parameter groups for checkpoints and the device copy
        "_optimizers_by_net",  # the Adam state the checkpoint holds and the device copies
        "_critic_names",  # which networks are critics: sizes the device's critic step
        "_target_names",  # which target follows which network: the device's target update
        "select_action",  # acting runs on the NumPy mirror of the actor
        "update",  # stores transitions and calls _train_steps, which the backend overrides
        "end_episode",  # resets exploration noise, a host-side generator
        "_greedy_action",  # evaluation acts on the NumPy actor
        "_training_action",  # exploration acts on the NumPy actor
        "_actor_forward",  # the NumPy actor's forward pass, used only for acting
        "_policy",  # SAC acts by sampling the NumPy actor
        "_checkpoint_kind",  # the agent's name in checkpoint error messages
        "_inference_network",  # the ONNX and C export read the NumPy mirror
        "_tanh_scale_policy",  # builds that exported policy
        "_draw_target_noise",  # TD3's target noise, drawn on the host as the device step's input
        "_draw_policy_noise",  # SAC's policy noise, drawn on the host as the device step's input
        "_is_actor_step",  # TD3's policy-delay schedule picks the device step's kind
        "_step_means",  # TD3's metric averaging over critic and actor steps
        "_critic_forward",  # called only by stubbed NumPy maths and by the maths tests
        "_min_target_q",  # called only by stubbed NumPy target computations
        "_bootstrapped",  # called only by stubbed NumPy target computations
        "_target_pairs",  # called only by the stubbed NumPy _polyak
    }
)


_DESCRIPTORS = (property, classmethod, staticmethod)


def numpy_maths_left_to_torch_backend(torch_cls: type) -> list[str]:
    """
    ``"Class.member"`` for each member a NumPy agent class in ``torch_cls``'s MRO defines that the
    backend neither shares (``_SHARED_WITH_TORCH_BACKEND``) nor overrides or stubs: NumPy training
    maths that a call would run on the mirror. Empty for a backend that stubs it all. A name
    added to ``_SHARED_WITH_TORCH_BACKEND`` is never reported, so a pull request adding one says
    why.
    """
    left = []
    for numpy_cls in torch_cls.__mro__:
        if not (issubclass(numpy_cls, OffPolicyAgent) and numpy_cls.BACKEND == "numpy"):
            continue
        for name, member in vars(numpy_cls).items():
            is_method = callable(member) or isinstance(member, _DESCRIPTORS)
            if not is_method or name.startswith("__") or name in _SHARED_WITH_TORCH_BACKEND:
                continue
            owner = next(cls for cls in torch_cls.__mro__ if name in vars(cls))
            if owner is numpy_cls:
                left.append(f"{numpy_cls.__name__}.{name}")
    return sorted(left)


# ---------------------------------------------------------------------------
# Checkpoint entries (tests/test_checkpoint_observation_settings.py)
# ---------------------------------------------------------------------------


def with_extra_checkpoint_entry(agent_cls: type, key: str) -> type:
    """A subclass of ``agent_cls`` whose checkpoint holds one more entry, ``key``, beside its own."""

    class _WithEntry(agent_cls):  # type: ignore[misc, valid-type]
        def _extra_checkpoint_state(self) -> dict[str, np.ndarray]:
            return {**super()._extra_checkpoint_state(), key: np.zeros(1)}

    return _WithEntry


def spy_on_ppo_rollout_training(monkeypatch: Any, agent: AnyPPOAgent, spy: Callable) -> None:
    """Replace PPO's training on a full rollout with ``spy(original, rollout)`` for one test,
    ``rollout`` being the :class:`RolloutColumns` it trains on."""
    _spy_on(monkeypatch, agent, "_train_on_rollout", spy)


def policy_head_names(agent: LearningAgent) -> tuple[str, str]:
    """The weight and bias of the layer whose outputs are one per action (logits or Q-values):
    column ``j`` of the weight and entry ``j`` of the bias feed only action ``j``."""
    if isinstance(agent, ReinforceAgent | DQNAgent):
        return "W2", "b2"
    if isinstance(agent, ActorCriticBase):
        return "W_pi", "b_pi"
    raise TypeError(f"{type(agent).__name__} has no discrete policy head")
