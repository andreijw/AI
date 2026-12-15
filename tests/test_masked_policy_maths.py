"""The softmax policies over the legal actions only: PPO, Actor-Critic and REINFORCE with masks.

A mask ``m`` replaces each illegal logit with ``-inf`` before the softmax, so ``π = 0`` exactly off
the legal set ``L`` and the policy is the softmax of the legal logits. The gradient of
``log π(a)`` with respect to an illegal logit is 0, which the unchanged expression
``onehot(a) − π`` already gives with masked ``π``; the entropy's ``π · (log π + H)`` gives 0
there too, through the ``1e-8`` clip before the logarithm. These tests check that with finite
differences, then that PPO's update uses each step's stored mask, and that every agent learns a
bandit whose best arm is illegal.
"""

import numpy as np
import pytest

from rl_core.agents import ActorCriticAgent, PPOAgent, ReinforceAgent
from rl_core.training import Trainer
from tests.agent_internals import (
    boxed_gradients,
    forward_batch,
    gradient_check_parameters,
    loss_and_grads,
    policy_head_names,
    ppo_minibatch_loss_and_grads,
    ppo_rollout_masks,
    probabilities,
    spy_on_ppo_minibatches,
    weights,
)
from tests.helpers import assert_gradients_match
from tests.masked_env import MaskedChoiceEnv

OBS_DIM, HIDDEN_DIM, ACTION_DIM = 4, 6, 3
EPS = 1e-5  # perturbation used by tests.helpers.numerical_grad
DISCRETE_AGENTS = [ReinforceAgent, ActorCriticAgent, PPOAgent]
# One row per step: two legal, two legal, one legal (its log-probability is 0 whatever the
# weights), all three legal, and two legal again.
MASKS = np.array([[1, 0, 1], [0, 1, 1], [0, 0, 1], [1, 1, 1], [1, 1, 0], [1, 0, 1]], dtype=bool)
ACTIONS = np.array([2, 1, 2, 0, 1, 0])  # each legal in its row


def _agent(agent_cls, **config):
    settings = {"hidden_dim": HIDDEN_DIM, "seed": 24, "value_coef": 0.5, "entropy_coef": 0.3}
    return agent_cls(observation_dim=OBS_DIM, action_dim=ACTION_DIM, config={**settings, **config})


def _observations() -> np.ndarray:
    return np.random.default_rng(4).standard_normal((len(MASKS), OBS_DIM))


def _assert_away_from_kinks(agent, observations: np.ndarray) -> None:
    pre_activation = observations @ weights(agent)["W1"] + weights(agent)["b1"]
    assert np.abs(pre_activation).min() > 100 * EPS * np.abs(observations).max(), (
        "A hidden unit sits on the ReLU kink."
    )
    active = pre_activation > 0
    assert active.any() and not active.all(), "Need both active and inactive hidden units."
    legal = [probabilities(agent, o, m)[m] for o, m in zip(observations, MASKS, strict=True)]
    assert min(float(p.min()) for p in legal) > 1e-6, "A legal probability is near the clip floor."


# ---------------------------------------------------------------------------
# Masked probabilities
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("agent_cls", DISCRETE_AGENTS)
def test_masked_probabilities_are_the_softmax_of_the_legal_logits(agent_cls):
    agent = _agent(agent_cls)
    for observation, mask in zip(_observations(), MASKS, strict=True):
        unmasked = probabilities(agent, observation)
        masked = probabilities(agent, observation, mask)
        assert np.all(masked[~mask] == 0.0), "an illegal action must have probability exactly 0"
        np.testing.assert_allclose(
            masked[mask], unmasked[mask] / unmasked[mask].sum(), rtol=1e-12,
            err_msg="the legal actions keep their relative preferences",
        )  # fmt: skip
        if mask.sum() == 1:
            assert masked[mask][0] == 1.0, "a single legal action is certain"


def test_a_batch_of_masks_matches_the_single_observation_forward():
    agent = _agent(PPOAgent)
    probs, _, _ = forward_batch(agent, _observations(), MASKS)
    for row, (observation, mask) in enumerate(zip(_observations(), MASKS, strict=True)):
        np.testing.assert_allclose(probs[row], probabilities(agent, observation, mask), rtol=1e-12)


def test_an_all_legal_mask_changes_no_probability_bit():
    agent = _agent(PPOAgent)
    everything = np.ones((len(MASKS), ACTION_DIM), dtype=bool)
    observations = _observations()
    np.testing.assert_array_equal(
        forward_batch(agent, observations, everything)[0], forward_batch(agent, observations)[0]
    )


def test_masked_entropy_is_at_most_the_log_of_the_legal_count():
    agent = _agent(PPOAgent, entropy_coef=0.0)
    observations = _observations()
    for row in range(len(MASKS)):
        components, _, _ = ppo_minibatch_loss_and_grads(
            agent, observations[row : row + 1], ACTIONS[row : row + 1], np.zeros(1), np.zeros(1),
            np.zeros(1), action_masks=MASKS[row : row + 1],
        )  # fmt: skip
        legal = int(MASKS[row].sum())
        assert np.isfinite(components["entropy"]), "masked entropy must not be NaN"
        assert components["entropy"] <= np.log(legal) + 1e-12, (
            f"entropy over {legal} legal actions cannot exceed log({legal})"
        )
        if legal == 1:
            assert components["entropy"] == 0.0, "one legal action leaves nothing to explore"


# ---------------------------------------------------------------------------
# Gradient checks with masks
# ---------------------------------------------------------------------------


def test_masked_ppo_gradients_match_finite_differences():
    agent = _agent(PPOAgent)
    observations = _observations()
    returns = np.random.default_rng(5).uniform(-1.0, 2.0, size=len(MASKS))
    advantages = np.array([1.0, -0.8, 0.6, -1.2, 0.9, -0.4])
    probs, _, _ = forward_batch(agent, observations, MASKS)
    current = np.log(probs[np.arange(len(MASKS)), ACTIONS])
    # Ratios 1.5, 0.6, 1 (the certain step), 0.7, 1.4, 1.1: some clip, some do not, none on an edge.
    old_log_probs = current - np.log([1.5, 0.6, 1.0, 0.7, 1.4, 1.1])
    _assert_away_from_kinks(agent, observations)

    def call():
        return ppo_minibatch_loss_and_grads(
            agent, observations, ACTIONS, returns, advantages, old_log_probs, action_masks=MASKS
        )

    _, grads, clipped = call()
    assert 0 < clipped < len(MASKS), "Some steps must clip and some must not."
    params, sync = gradient_check_parameters(agent)

    def loss() -> float:
        sync()
        return call()[0]["total"]

    assert_gradients_match(loss, params, boxed_gradients(grads))


@pytest.mark.parametrize("agent_cls", [ReinforceAgent, ActorCriticAgent])
def test_masked_episode_gradients_match_finite_differences(agent_cls):
    agent = _agent(agent_cls)
    observations = _observations()
    returns = np.array([0.7, -1.2, 0.4, 1.5, -0.9, 0.3])
    _assert_away_from_kinks(agent, observations)
    params, sync = gradient_check_parameters(agent)

    # Actor-Critic's default advantages G − V(s) move with the weights; hold them constant.
    advantages = None if agent_cls is ReinforceAgent else np.array([0.8, -1.1, 0.5, 1.3, -0.6, 0.2])

    def call():
        return loss_and_grads(agent, observations, ACTIONS, returns, advantages, MASKS)

    def loss() -> float:
        sync()
        value = call()[0]
        return value["total"] if isinstance(value, dict) else value

    assert_gradients_match(loss, params, boxed_gradients(call()[1]))


@pytest.mark.parametrize("agent_cls", DISCRETE_AGENTS)
def test_an_illegal_action_gets_exactly_no_gradient(agent_cls):
    """The finite-difference check compares to a tolerance; here the illegal columns of the policy
    head must be exactly zero, step by step."""
    agent = _agent(agent_cls)
    observations = _observations()
    weight, bias = policy_head_names(agent)
    for row in range(len(MASKS)):
        args = (observations[row : row + 1], ACTIONS[row : row + 1])
        if agent_cls is PPOAgent:
            probs, _, _ = forward_batch(agent, args[0], MASKS[row : row + 1])
            old = np.log(probs[0, ACTIONS[row : row + 1]])
            _, grads, _ = ppo_minibatch_loss_and_grads(
                agent, *args, np.ones(1), np.array([0.7]), old, action_masks=MASKS[row : row + 1]
            )
        else:
            _, grads = loss_and_grads(agent, *args, np.ones(1), action_masks=MASKS[row : row + 1])
        illegal = ~MASKS[row]
        assert np.all(grads[weight][:, illegal] == 0.0), f"{weight} moved an illegal action"
        assert np.all(np.asarray(grads[bias])[illegal] == 0.0), f"{bias} moved an illegal action"


# ---------------------------------------------------------------------------
# PPO keeps each step's mask for its update
# ---------------------------------------------------------------------------


def _masked_episode(length: int = 8) -> dict[str, np.ndarray]:
    """An episode whose observations carry their own masks, so a spy can read them back after the
    mini-batches are shuffled: the first ACTION_DIM entries are the mask."""
    masks = MASKS[np.arange(length) % len(MASKS)]
    observations = np.hstack([masks.astype(np.float64), np.linspace(0.1, 0.9, length)[:, None]])
    return {
        "observations": observations,
        "actions": ACTIONS[np.arange(length) % len(MASKS)],
        "rewards": np.linspace(-1.0, 1.0, length),
        "dones": np.arange(length) == length - 1,
        "action_masks": masks,
    }


def test_ppo_stores_each_steps_mask_with_the_episode():
    agent = PPOAgent(ACTION_DIM + 1, ACTION_DIM, {"seed": 3, "hidden_dim": HIDDEN_DIM})
    episode = _masked_episode()
    np.testing.assert_array_equal(ppo_rollout_masks(agent, episode), episode["action_masks"])


def test_ppo_updates_with_the_masks_its_steps_were_taken_under(monkeypatch):
    """Before the first step of an update the new policy is the old one, so every ratio is 1, but
    only if the old log-probabilities and the mini-batch use the same, stored, mask."""
    agent = PPOAgent(
        ACTION_DIM + 1, ACTION_DIM,
        {"seed": 3, "hidden_dim": HIDDEN_DIM, "minibatch_size": 3, "ppo_epochs": 2},
    )  # fmt: skip
    calls = []

    def spy(original, observations, actions, returns, advantages, old_log_probs, *args, **kwargs):
        masks = observations[:, :ACTION_DIM] > 0.5
        given = kwargs.get("action_masks")
        assert given is not None, "the mini-batch must be given its steps' masks"
        np.testing.assert_array_equal(given, masks, err_msg="each step keeps its own mask")
        if not calls:
            probs, _, _ = forward_batch(agent, observations, masks)
            new = np.log(probs[np.arange(len(actions)), actions])
            np.testing.assert_allclose(
                new, old_log_probs, rtol=0, atol=1e-12,
                err_msg="the old log-probabilities must be those of the masked policy",
            )  # fmt: skip
        calls.append(len(actions))
        return original(observations, actions, returns, advantages, old_log_probs, *args, **kwargs)

    spy_on_ppo_minibatches(monkeypatch, agent, spy)
    metrics = agent.update(_masked_episode())
    assert calls, "the update must train"
    assert np.isfinite(list(metrics.values())).all(), f"masked metrics must be finite: {metrics}"


# ---------------------------------------------------------------------------
# Learning, at test scale: a one-state bandit whose best arm is illegal
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("agent_cls", DISCRETE_AGENTS)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_each_agent_learns_the_best_legal_arm(agent_cls, seed, tmp_path):
    """Arm 3 pays most and is never legal; of the legal arms, arm 2 pays most. The agent must
    never take arm 3 and must come to prefer arm 2. Episodes are six pulls, since REINFORCE's
    baseline is its episode's mean return; gamma 0.01 makes each pull's return its own payoff.

    Over seeds 0-14 arm 2's final probability is at least 0.996 for REINFORCE and 0.97 for PPO.
    Actor-Critic reaches 0.94 or more on 14 of them and collapses onto arm 0 on seed 10, with
    or without a mask (the same run with every arm legal and arm 3 paying -1 does too): that is
    the Actor-Critic's own early collapse, not masking, so the seeds here are 0-2."""
    env = MaskedChoiceEnv(
        length=6, patterns=[(1, 1, 1, 0)], payoffs=(0.0, 1.0, 2.0, 10.0), last_mask="pattern"
    )
    config = {"seed": seed, "hidden_dim": 8, "optimizer": "adam", "learning_rate": 0.02,
              "entropy_coef": 0.0, "gamma": 0.01}  # fmt: skip
    if agent_cls is PPOAgent:
        config["rollout_steps"] = 24
    agent = agent_cls(observation_dim=5, action_dim=4, config=config)
    trainer = Trainer(
        env=env, agent=agent,
        config={"num_episodes": 150, "max_steps_per_episode": 6, "eval_frequency": 10_000,
                "save_frequency": 10_000, "checkpoint_dir": str(tmp_path)},
    )  # fmt: skip
    trainer.train()

    assert env.illegal == 0, "no illegal arm may be taken in training"
    observation = np.array([1.0, 1.0, 1.0, 0.0, 0.0])
    mask = np.array([True, True, True, False])
    probs = probabilities(agent, observation, mask)
    assert probs[3] == 0.0, "the illegal arm keeps probability exactly 0"
    assert probs[2] > 0.9, f"the best legal arm must be preferred, got {probs}"
