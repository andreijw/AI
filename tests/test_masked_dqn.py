"""The DQN family with action masks: acting, the Bellman target and the replay buffer's mask column.

With ``m`` the legal actions of a state, DQN acts by the first largest legal ``Q(s, ·)`` and
explores uniformly among the legal actions. Its target is

    y = r + (1 − terminated) γ max_{a' ∈ L(s')} Q_target(s', a')

and with ``double_q`` the online network's argmax over ``L(s')`` is valued by the target network.
A terminated step's next state may have no legal action at all (the episode is over); its target
is ``r``, with no NaN from ``0 · −inf``. The replay buffer stores each transition's next-state mask
in a column made on the first masked batch.
"""

import warnings

import numpy as np
import pytest

from rl_core.agents import DQNAgent
from rl_core.agents.replay_buffer import ReplayBuffer
from tests.agent_internals import bellman_targets, q_values, set_weights, spy_on_q_values, weights
from tests.helpers import assert_same_checkpoint

OBS_DIM, ACTION_DIM, HIDDEN_DIM = 4, 3, 6
VARIANTS = [
    pytest.param({}, id="plain"),
    pytest.param({"double_q": True}, id="double"),
    pytest.param({"dueling": True}, id="dueling"),
    pytest.param({"dueling": True, "double_q": True}, id="dueling-double"),
]


def _agent(**config) -> DQNAgent:
    settings = {"hidden_dim": HIDDEN_DIM, "seed": 31}
    return DQNAgent(observation_dim=OBS_DIM, action_dim=ACTION_DIM, config={**settings, **config})


def _zero_trunk(agent: DQNAgent, online_bias, target_bias) -> DQNAgent:
    """Make Q(s, ·) the output bias for every state, separately for the two networks."""
    current = weights(agent)
    set_weights(
        agent,
        W1=np.zeros_like(current["W1"]),
        b1=np.zeros_like(current["b1"]),
        b2=np.asarray(online_bias, dtype=np.float64),
        target_W1=np.zeros_like(current["target_W1"]),
        target_b1=np.zeros_like(current["target_b1"]),
        target_b2=np.asarray(target_bias, dtype=np.float64),
    )
    return agent


def _observations(n: int, seed: int = 3) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal((n, OBS_DIM))


# ---------------------------------------------------------------------------
# Acting
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("training", [True, False])
def test_greedy_acting_takes_the_first_largest_legal_q(training):
    agent = _zero_trunk(_agent(epsilon_start=0.0, epsilon_end=0.0), [5.0, 1.0, 1.0], [0, 0, 0])
    obs = _observations(1)[0]
    assert agent.select_action(obs, training) == 0, "unmasked, action 0 has the largest Q"
    assert agent.select_masked_action(obs, np.array([False, True, True]), training) == 1, (
        "action 0 is illegal; actions 1 and 2 tie, and the first of them is taken"
    )


def test_exploring_picks_only_legal_actions_and_each_of_them_alike():
    agent = _agent(epsilon_start=1.0, epsilon_end=1.0)
    mask = np.array([True, False, True])
    obs = _observations(1)[0]
    draws = 3000
    chosen = np.array([agent.select_masked_action(obs, mask, True) for _ in range(draws)])
    assert set(chosen.tolist()) == {0, 2}, "exploration took an illegal action"
    # Binomial(3000, 1/2): sd ≈ 27; 1500 ± 150 is more than five standard deviations.
    assert abs(int((chosen == 0).sum()) - draws // 2) < 150, (
        "the legal actions are not equally likely"
    )


def test_masked_acting_advances_the_exploration_schedule_as_unmasked_acting_does():
    agent, twin = _agent(exploration_steps=10), _agent(exploration_steps=10)
    obs = _observations(1)[0]
    for _ in range(4):
        agent.select_masked_action(obs, np.ones(ACTION_DIM, dtype=bool), True)
        twin.select_action(obs, True)
    assert agent.update({})["epsilon"] == twin.update({})["epsilon"] < 1.0


def test_with_every_action_legal_masked_acting_draws_what_unmasked_acting_draws():
    agent, twin = (
        _agent(epsilon_start=0.5, epsilon_end=0.5),
        _agent(epsilon_start=0.5, epsilon_end=0.5),
    )
    observations = _observations(200)
    every = np.ones(ACTION_DIM, dtype=bool)
    masked = [agent.select_masked_action(obs, every, True) for obs in observations]
    assert masked == [twin.select_action(obs, True) for obs in observations]


# ---------------------------------------------------------------------------
# Bellman targets over the next state's legal actions
# ---------------------------------------------------------------------------

# Q_online(s', ·) = [10, 30, 20] and Q_target(s', ·) = [4, 3, 2] in every state; γ = 0.5.
ONLINE, TARGET = [10.0, 30.0, 20.0], [4.0, 3.0, 2.0]
REWARDS = np.array([1.0, 0.5, 2.0])
TERMINATED = np.array([False, False, True])
NEXT_MASKS = np.array([[False, False, True], [True, True, False], [False, False, False]])


@pytest.mark.parametrize(
    ("double_q", "expected", "unmasked"),
    [
        # Legal maxima of Q_target: row 0 {2} → 2, row 1 {0, 1} → 4; row 2 is terminated.
        #   y = [1 + 0.5·2, 0.5 + 0.5·4, 2] = [2, 2.5, 2]; unmasked, row 0 would take 4: 3.
        (False, [2.0, 2.5, 2.0], [3.0, 2.5, 2.0]),
        # Q_online's legal argmax: row 0 {2} → 2 (its unmasked argmax 1 is illegal), row 1 {0, 1}
        # → 1. Q_target values them at 2 and 3: y = [1 + 1, 0.5 + 1.5, 2] = [2, 2, 2].
        # Unmasked, Q_online would choose 1 in row 0 too, valued 3: 2.5.
        (True, [2.0, 2.0, 2.0], [2.5, 2.0, 2.0]),
    ],
    ids=["max", "double_q"],
)
def test_targets_bootstrap_from_the_next_states_legal_actions_only(double_q, expected, unmasked):
    agent = _zero_trunk(_agent(gamma=0.5, double_q=double_q), ONLINE, TARGET)
    next_obs = _observations(3)
    with warnings.catch_warnings(), np.errstate(all="raise"):
        warnings.simplefilter("error")
        targets = bellman_targets(agent, REWARDS, next_obs, TERMINATED, NEXT_MASKS)
    np.testing.assert_allclose(targets, expected, rtol=1e-12)
    np.testing.assert_allclose(bellman_targets(agent, REWARDS, next_obs, TERMINATED), unmasked)


@pytest.mark.parametrize("config", VARIANTS)
def test_an_illegal_q_value_never_reaches_a_target_or_an_action(config, monkeypatch):
    """Whatever an illegal action's Q-value is, the targets and the greedy actions are the same:
    the network's illegal outputs are never used (for dueling DQN, whose illegal advantage column
    does train through the mean, this is the guarantee that matters)."""
    agent = _agent(gamma=0.9, epsilon_start=0.0, epsilon_end=0.0, **config)
    rng = np.random.default_rng(5)
    n = 8
    next_obs = _observations(n, seed=6)
    masks = rng.random((n, ACTION_DIM)) < 0.6
    masks[np.arange(n), rng.integers(0, ACTION_DIM, size=n)] = True
    rewards, ends = rng.standard_normal(n), np.zeros(n, dtype=bool)

    honest = bellman_targets(agent, rewards, next_obs, ends, masks)
    honest_actions = [
        agent.select_masked_action(o, m, False) for o, m in zip(next_obs, masks, strict=True)
    ]

    def inflated(original, observations, target=False):
        q, hidden = original(observations, target=target)
        legal = masks if q.ndim == 2 else masks[_row_of(next_obs, observations)]
        return np.where(legal, q, 1e9), hidden

    spy_on_q_values(monkeypatch, agent, inflated)
    np.testing.assert_array_equal(
        bellman_targets(agent, rewards, next_obs, ends, masks), honest,
        err_msg="an illegal Q-value moved a target",
    )  # fmt: skip
    actions = [
        agent.select_masked_action(o, m, False) for o, m in zip(next_obs, masks, strict=True)
    ]
    assert actions == honest_actions, "an illegal Q-value changed a greedy action"
    assert not np.array_equal(bellman_targets(agent, rewards, next_obs, ends), honest), (
        "unmasked, the inflated Q-values should move the targets"
    )


def _row_of(observations: np.ndarray, observation: np.ndarray) -> int:
    return int(np.flatnonzero((observations == observation).all(axis=1))[0])


# ---------------------------------------------------------------------------
# The replay buffer's next-state mask column
# ---------------------------------------------------------------------------


def _buffer(capacity: int = 5, mask_width: int | None = ACTION_DIM) -> ReplayBuffer:
    return ReplayBuffer(capacity, OBS_DIM, seed=0, mask_width=mask_width)


def _transitions(start: int, n: int, masked: bool = True) -> dict[str, np.ndarray]:
    """Transitions numbered from ``start``: observation entry 0 is the number, and the next
    state's legal action is the number modulo ``ACTION_DIM``."""
    steps = np.arange(start, start + n)
    batch = {
        "observations": np.tile(steps[:, None], (1, OBS_DIM)).astype(np.float64),
        "actions": steps % ACTION_DIM,
        "rewards": steps.astype(np.float64),
        "next_observations": np.tile(steps[:, None] + 0.5, (1, OBS_DIM)),
        "dones": np.zeros(n, dtype=bool),
    }
    if masked:
        batch["next_action_masks"] = np.arange(ACTION_DIM) == (steps % ACTION_DIM)[:, None]
    return batch


def _add(buffer: ReplayBuffer, batch: dict[str, np.ndarray]) -> None:
    buffer.add_batch(
        batch["observations"], batch["actions"], batch["rewards"], batch["next_observations"],
        batch["dones"], next_action_masks=batch.get("next_action_masks"),
    )  # fmt: skip


def test_an_unmasked_buffer_has_no_mask_column_and_samples_none():
    buffer = _buffer()
    _add(buffer, _transitions(0, 3, masked=False))
    assert buffer.next_action_masks is None
    assert "next_action_masks" not in buffer.sample(3)
    assert "replay_next_action_masks" not in buffer.checkpoint_state()


def test_masks_stay_with_their_transitions_through_wraparound_and_sampling():
    buffer = _buffer(capacity=5)
    _add(buffer, _transitions(0, 3))
    _add(buffer, _transitions(3, 4))  # wraps: 7 transitions into 5 slots
    sample = buffer.sample(5)
    numbers = sample["observations"][:, 0].astype(int)
    assert sorted(numbers.tolist()) == [2, 3, 4, 5, 6], "the oldest two were overwritten"
    expected = np.arange(ACTION_DIM) == (numbers % ACTION_DIM)[:, None]
    np.testing.assert_array_equal(sample["next_action_masks"], expected)
    assert sample["next_action_masks"].dtype == bool


def test_a_batch_larger_than_the_buffer_keeps_its_last_masks():
    buffer = _buffer(capacity=4)
    _add(buffer, _transitions(0, 7))
    sample = buffer.sample(4)
    numbers = sample["observations"][:, 0].astype(int)
    assert sorted(numbers.tolist()) == [3, 4, 5, 6]
    np.testing.assert_array_equal(
        sample["next_action_masks"], np.arange(ACTION_DIM) == (numbers % ACTION_DIM)[:, None]
    )


@pytest.mark.parametrize("first_masked", [True, False], ids=["masked first", "unmasked first"])
def test_a_buffer_does_not_mix_transitions_with_and_without_masks(first_masked):
    buffer = _buffer()
    _add(buffer, _transitions(0, 2, masked=first_masked))
    with pytest.raises(ValueError, match="mix"):
        _add(buffer, _transitions(2, 2, masked=not first_masked))
    assert len(buffer) == 2, "the refused batch stored nothing"


def test_an_emptied_buffer_takes_either_kind_again():
    buffer = _buffer()
    _add(buffer, _transitions(0, 2))
    buffer.clear()
    _add(buffer, _transitions(2, 2, masked=False))
    assert "next_action_masks" not in buffer.sample(2)


@pytest.mark.parametrize(
    ("masks", "match"),
    [
        (np.ones((3, ACTION_DIM + 1), dtype=bool), "shape"),
        (np.ones((2, ACTION_DIM), dtype=bool), "shape"),
        (np.array([[True, False, False], [False, False, False], [False, True, False]]), "row 1"),
    ],
    ids=["width", "length", "no legal action before a non-terminal row"],
)
def test_a_mask_column_the_buffer_cannot_use_is_refused(masks, match):
    buffer = _buffer()
    batch = {**_transitions(0, 3), "next_action_masks": masks}
    with pytest.raises(ValueError, match=match):
        _add(buffer, batch)
    assert len(buffer) == 0


def test_a_terminal_transition_may_lead_to_no_legal_action():
    buffer = _buffer()
    batch = _transitions(0, 2)
    batch["next_action_masks"][1] = False
    batch["dones"][1] = True
    _add(buffer, batch)
    assert len(buffer) == 2


def test_a_buffer_without_a_mask_width_takes_no_masks():
    buffer = _buffer(mask_width=None)
    with pytest.raises(ValueError, match="takes no action masks"):
        _add(buffer, _transitions(0, 2))


def test_the_mask_column_survives_a_checkpoint():
    buffer, restored = _buffer(), _buffer()
    _add(buffer, _transitions(0, 7))
    state = buffer.checkpoint_state()
    assert state["replay_next_action_masks"].shape == (5, ACTION_DIM)
    restored.restore(state)
    np.testing.assert_array_equal(restored.sample(5)["next_action_masks"],
                                  buffer.sample(5)["next_action_masks"])  # fmt: skip


def test_an_unmasked_checkpoint_restores_an_unmasked_buffer():
    masked, plain = _buffer(), _buffer()
    _add(masked, _transitions(0, 3))
    _add(plain, _transitions(0, 3, masked=False))
    masked.restore(plain.checkpoint_state())
    assert masked.next_action_masks is None and "next_action_masks" not in masked.sample(3)


@pytest.mark.parametrize(
    ("column", "mask_width", "problem"),
    [
        (np.ones((3, ACTION_DIM + 1), dtype=bool), ACTION_DIM, "expected"),
        (np.ones((2, ACTION_DIM), dtype=bool), ACTION_DIM, "expected"),
        (np.ones((3, ACTION_DIM), dtype=np.float64), ACTION_DIM, "expected"),
        (np.ones((3, ACTION_DIM), dtype=bool), None, "takes no action masks"),
    ],
    ids=["width", "length", "dtype", "unexpected"],
)
def test_a_malformed_saved_mask_column_is_refused(column, mask_width, problem):
    source = _buffer()
    _add(source, _transitions(0, 3))
    state = {**source.checkpoint_state(), "replay_next_action_masks": column}
    buffer = _buffer(mask_width=mask_width)
    _add(buffer, _transitions(10, 1, masked=mask_width is not None))
    with pytest.raises(ValueError, match=f"replay_next_action_masks.*{problem}"):
        buffer.restore(state)
    assert len(buffer) == 1, "a checkpoint that fails validation changes nothing"


# ---------------------------------------------------------------------------
# The agent: update, refusals and checkpoints
# ---------------------------------------------------------------------------


def _masked_batch(n: int = 6) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(8)
    masks = np.tile([False, True, True], (n + 1, 1))
    return {
        "observations": rng.standard_normal((n, OBS_DIM)),
        "actions": rng.integers(1, ACTION_DIM, size=n),
        "rewards": np.zeros(n),
        "next_observations": rng.standard_normal((n, OBS_DIM)),
        "dones": np.zeros(n, dtype=bool),
        "terminated": np.zeros(n, dtype=bool),
        "action_masks": masks[:-1],
        "next_action_masks": masks[1:],
    }


def test_update_bootstraps_from_the_stored_masks():
    """Q_target(s', ·) = [100, 0, 0] and Q_online = 0 with action 0 illegal everywhere: the
    target is 0.9 · 0 = 0 and the loss 0. Ignoring the masks would give targets of 90."""
    agent = _zero_trunk(
        _agent(gamma=0.9, batch_size=6, min_buffer_size=6, learning_rate=1e-9),
        [0.0, 0.0, 0.0], [100.0, 0.0, 0.0],
    )  # fmt: skip
    metrics = agent.update(_masked_batch())
    assert metrics["loss"] == 0.0, "the target bootstrapped from the illegal action 0"


def test_an_update_with_masks_for_only_one_side_of_its_steps_is_refused():
    batch = _masked_batch()
    del batch["next_action_masks"]
    with pytest.raises(ValueError, match="next_action_masks"):
        _agent().update(batch)


def test_an_update_whose_action_was_illegal_is_refused():
    batch = _masked_batch()
    batch["actions"][2] = 0
    with pytest.raises(ValueError, match="step 2.*illegal"):
        _agent().update(batch)


def test_a_masked_agent_resumes_from_a_checkpoint_with_its_masks(tmp_path):
    agent = _agent(batch_size=4, min_buffer_size=4)
    agent.update(_masked_batch())
    path = tmp_path / "masked.npz"
    agent.save(str(path))
    with np.load(path) as data:
        assert data["replay_next_action_masks"].shape == (6, ACTION_DIM)
    loaded = _agent(seed=99, batch_size=4, min_buffer_size=4)
    loaded.load(str(path))
    assert_same_checkpoint(agent, loaded, tmp_path)
    np.testing.assert_array_equal(
        q_values(loaded, _observations(2)), q_values(agent, _observations(2))
    )
