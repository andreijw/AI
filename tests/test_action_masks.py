"""Action masks from the environment to the agent: ``info["action_mask"]`` read and checked
(``rl_core.environments.action_masks``), the maths on scores (``rl_core.agents.action_masks``), the
trainer carrying each step's mask to acting and to the batch, and an exported policy choosing
among the legal actions."""

import gymnasium as gym
import numpy as np
import pytest

from rl_core.agents import (
    ActorCriticAgent,
    BaseAgent,
    DQNAgent,
    PPOAgent,
    RandomAgent,
    ReinforceAgent,
)
from rl_core.agents.action_masks import (
    batch_action_masks,
    legal_logits,
    masked_argmax,
    uniform_legal_action,
)
from rl_core.agents.inference import DenseLayer, InferencePolicy
from rl_core.environments import ACTION_MASK_KEY
from rl_core.environments.action_masks import (
    action_mask_from_info,
    choose_action,
    require_legal_action,
)
from rl_core.export.rollout import greedy_rollout, policy_disagreements
from rl_core.training import Trainer
from tests.masked_env import ACTIONS, AllLegalMask, MaskedChoiceEnv

OBS_DIM = ACTIONS + 1
EVAL_SEED = 7

# ---------------------------------------------------------------------------
# Reading a mask from info
# ---------------------------------------------------------------------------


def test_the_key_is_gymnasiums():
    assert ACTION_MASK_KEY == "action_mask", "Gymnasium's Taxi reports info['action_mask']"


@pytest.mark.parametrize(
    "given",
    [np.array([1, 0, 1], dtype=np.int8), np.array([True, False, True]), [1, 0, 1]],
    ids=["int8", "bool", "json list"],
)
def test_a_mask_of_ones_and_zeros_is_read_as_booleans(given):
    mask = action_mask_from_info({"action_mask": given}, 3)
    assert mask is not None and mask.dtype == bool
    np.testing.assert_array_equal(mask, [True, False, True])


def test_the_mask_read_is_a_copy_of_the_environments():
    """An environment that rewrites one buffer in place must not change masks already stored."""
    reported = np.array([True, False, True])
    mask = action_mask_from_info({"action_mask": reported}, 3)
    reported[:] = False
    np.testing.assert_array_equal(mask, [True, False, True])


def test_no_key_means_no_mask():
    assert action_mask_from_info({"is_success": True}, 3) is None


@pytest.mark.parametrize(
    ("given", "match"),
    [
        ([1, 0], "3 actions"),
        ([[1, 0, 1]], "3 actions"),
        ([1, 2, 0], "0 or 1"),
        ([1.0, np.nan, 0.0], "0 or 1"),
        ([0.5, 1.0, 0.0], "0 or 1"),
    ],
    ids=["short", "2-D", "two", "nan", "half"],
)
def test_a_malformed_mask_is_refused(given, match):
    with pytest.raises(ValueError, match=match):
        action_mask_from_info({"action_mask": given}, 3)


def test_a_mask_with_no_legal_action_is_refused_where_one_must_be_chosen():
    require_legal_action(np.array([False, True]), "episode 1, step 1")
    with pytest.raises(ValueError, match="no legal action.*episode 4, step 2"):
        require_legal_action(np.array([False, False]), "episode 4, step 2")


# ---------------------------------------------------------------------------
# The maths on scores
# ---------------------------------------------------------------------------


def test_legal_logits_keep_the_legal_values_and_rule_out_the_rest():
    values = np.array([[1.5, -2.0, 0.25], [3.0, 1.0, -1.0]])
    masks = np.array([[True, False, True], [False, True, True]])
    result = legal_logits(values, masks)
    np.testing.assert_array_equal(result[masks], values[masks])
    assert np.all(result[~masks] == -np.inf)


def test_masked_argmax_is_the_first_largest_legal_value():
    values = np.array([5.0, 5.0, 3.0, 5.0])
    assert masked_argmax(values, np.array([False, True, True, True])) == 1, (
        "action 0 is largest but illegal; the first largest legal one is 1"
    )
    batch = np.array([[5.0, 1.0, 2.0], [0.0, 4.0, 4.0]])
    np.testing.assert_array_equal(
        masked_argmax(batch, np.array([[False, True, True], [True, False, True]])), [2, 2]
    )


def test_masked_argmax_refuses_a_row_with_no_legal_action():
    """An argmax over no legal action would answer 0, which the mask rules out."""
    with pytest.raises(ValueError, match="no legal action"):
        masked_argmax(np.array([1.0, 2.0]), np.array([False, False]))
    with pytest.raises(ValueError, match="no legal action"):
        masked_argmax(np.ones((2, 2)), np.array([[True, False], [False, False]]))


def test_a_uniform_draw_refuses_a_mask_with_no_legal_action():
    """Exploring with nothing legal says why, rather than NumPy's ``high <= 0``."""
    with pytest.raises(ValueError, match="no legal action"):
        uniform_legal_action(np.random.default_rng(0), np.array([False, False]))


def test_a_batch_whose_action_is_illegal_under_its_own_mask_is_refused():
    masks = np.array([[True, False, True], [False, True, False]])
    batch = {"actions": np.array([2, 1]), "action_masks": masks}
    np.testing.assert_array_equal(batch_action_masks(batch, 2, 3), masks)
    with pytest.raises(ValueError, match="step 1.*action 0.*illegal"):
        batch_action_masks({**batch, "actions": np.array([2, 0])}, 2, 3)


# ---------------------------------------------------------------------------
# Choosing an action
# ---------------------------------------------------------------------------


def test_without_a_mask_the_agent_acts_as_before():
    agent, twin = (
        RandomAgent(OBS_DIM, ACTIONS, {"seed": 3}),
        RandomAgent(OBS_DIM, ACTIONS, {"seed": 3}),
    )
    obs = np.zeros(OBS_DIM)
    chosen = [choose_action(agent, obs, None, True) for _ in range(20)]
    assert chosen == [twin.select_action(obs, True) for _ in range(20)]


def test_the_random_agent_chooses_uniformly_among_the_legal_actions():
    agent = RandomAgent(OBS_DIM, ACTIONS, {"seed": 3})
    mask = np.array([True, False, True, True])
    for training in (True, False):
        counts = np.bincount(
            [choose_action(agent, np.zeros(OBS_DIM), mask, training) for _ in range(3000)],
            minlength=ACTIONS,
        )
        assert counts[1] == 0, "an illegal action is never chosen"
        assert counts[[0, 2, 3]].min() > 850, f"the legal actions are equally likely: {counts}"


def test_an_all_legal_mask_draws_what_no_mask_draws():
    agent, twin = (
        RandomAgent(OBS_DIM, ACTIONS, {"seed": 5}),
        RandomAgent(OBS_DIM, ACTIONS, {"seed": 5}),
    )
    everything = np.ones(ACTIONS, dtype=bool)
    obs = np.zeros(OBS_DIM)
    masked = [choose_action(agent, obs, everything, True) for _ in range(50)]
    assert masked == [choose_action(twin, obs, None, True) for _ in range(50)]


def test_choosing_with_no_legal_action_is_refused():
    agent = RandomAgent(OBS_DIM, ACTIONS, {"seed": 3})
    with pytest.raises(ValueError, match="no legal action"):
        choose_action(agent, np.zeros(OBS_DIM), np.zeros(ACTIONS, dtype=bool), True)


class Unmasked(RandomAgent):
    """An agent that cannot take masks: every discrete agent of the framework can."""

    select_masked_action = BaseAgent.select_masked_action


def test_an_agent_that_cannot_mask_says_so():
    agent = Unmasked(OBS_DIM, ACTIONS, {"seed": 3})
    with pytest.raises(ValueError, match="Unmasked.*action_mask"):
        choose_action(agent, np.zeros(OBS_DIM), np.ones(ACTIONS, dtype=bool), True)


# ---------------------------------------------------------------------------
# Training and evaluation through the Trainer
# ---------------------------------------------------------------------------


class Recorder(RandomAgent):
    """A random agent that keeps every batch it is given."""

    def __init__(self) -> None:
        super().__init__(OBS_DIM, ACTIONS, {"seed": 0})
        self.batches: list[dict] = []

    def update(self, batch):
        self.batches.append(batch)
        return {}


def _training(tmp_path, **overrides):
    return {"num_episodes": 4, "max_steps_per_episode": 50, "eval_frequency": 10_000,
            "save_frequency": 10_000, "checkpoint_dir": str(tmp_path), **overrides}  # fmt: skip


def _agent(agent_cls, **config):
    settings = {"seed": 1, "hidden_dim": 8}
    if agent_cls is PPOAgent:
        settings["rollout_steps"] = 8
    if agent_cls is DQNAgent:
        settings.update(batch_size=8, min_buffer_size=8)
    return agent_cls(OBS_DIM, ACTIONS, {**settings, **config})


@pytest.mark.parametrize(
    "agent_cls", [RandomAgent, ReinforceAgent, ActorCriticAgent, PPOAgent, DQNAgent]
)
def test_no_illegal_action_is_taken_in_training_or_evaluation(agent_cls, tmp_path):
    env, eval_env = MaskedChoiceEnv(), MaskedChoiceEnv()
    trainer = Trainer(
        env=env, agent=_agent(agent_cls), config=_training(tmp_path, num_episodes=20),
        eval_env=eval_env, eval_seed=EVAL_SEED,
    )  # fmt: skip
    trainer.train()
    trainer.evaluate(num_episodes=5)
    assert env.illegal == 0, "training took an illegal action"
    assert eval_env.illegal == 0, "evaluation took an illegal action"
    assert env.episode >= 19 and eval_env.episode >= 4, "the episodes were played"


@pytest.mark.parametrize("env_pool", ["inline", "threaded"])
@pytest.mark.parametrize("agent_cls", [RandomAgent, PPOAgent])
def test_several_environments_each_act_on_their_own_mask(agent_cls, env_pool, tmp_path):
    envs = [MaskedChoiceEnv(length=3 + i) for i in range(2)]
    trainer = Trainer(
        env=envs[0], agent=_agent(agent_cls),
        config=_training(tmp_path, num_episodes=12, num_envs=2, update_every=2, env_pool=env_pool),
        eval_env=MaskedChoiceEnv(), eval_seed=EVAL_SEED, extra_envs=envs[1:],
    )  # fmt: skip
    trainer.train()
    assert [env.illegal for env in envs] == [0, 0], "an environment got another's choice"


@pytest.mark.parametrize("in_place", [False, True], ids=["fresh arrays", "one array rewritten"])
def test_each_step_goes_to_the_agent_with_its_own_mask_and_the_next(in_place, tmp_path):
    env = MaskedChoiceEnv(length=4, in_place=in_place)
    agent = Recorder()
    Trainer(env=env, agent=agent, config=_training(tmp_path, num_episodes=3)).train()

    reported = iter(env.reported)  # each episode: its reset's mask, then one per step
    for batch in agent.batches:
        masks = [next(reported) for _ in range(len(batch["actions"]) + 1)]
        np.testing.assert_array_equal(
            batch["action_masks"], masks[:-1], err_msg="the mask each action was chosen under"
        )
        np.testing.assert_array_equal(
            batch["next_action_masks"], masks[1:], err_msg="the mask of each next observation"
        )
        assert batch["action_masks"].dtype == bool
    assert len(agent.batches) == 3


def test_an_unmasked_environment_adds_no_mask_to_the_batch(tmp_path):
    agent = Recorder()
    Trainer(env=MaskedChoiceEnv(report=False), agent=agent, config=_training(tmp_path)).train()
    assert all("action_masks" not in b and "next_action_masks" not in b for b in agent.batches)


def test_evaluation_alone_masks_on_its_own_environment(tmp_path):
    """record.py and robustness evaluate without training: each episode's reset decides."""
    eval_env = MaskedChoiceEnv()
    trainer = Trainer(
        env=MaskedChoiceEnv(report=False), agent=_agent(PPOAgent), config=_training(tmp_path),
        eval_env=eval_env, eval_seed=EVAL_SEED,
    )  # fmt: skip
    trainer.evaluate(num_episodes=6)
    assert eval_env.illegal == 0 and len(eval_env.reported) == 6 * 6


def test_an_agent_that_cannot_mask_is_refused_at_the_first_masked_step(tmp_path):
    trainer = Trainer(env=MaskedChoiceEnv(), agent=Unmasked(OBS_DIM, ACTIONS, {"seed": 0}),
                      config=_training(tmp_path))  # fmt: skip
    with pytest.raises(ValueError, match="Unmasked"):
        trainer.train()


@pytest.mark.parametrize(
    ("env_kwargs", "max_steps", "match"),
    [
        ({"unmasked_steps": [2]}, 50, "episode 1.*step 2.*action_mask"),
        ({"patterns": [(0, 0, 0, 0)]}, 50, "no legal action.*episode 1, step 1"),
        ({"patterns": [(1, 1, 1)]}, 50, "4 actions"),
        ({"end": "truncated"}, 50, "no legal action.*truncated.*episode 1, step 5"),
        (
            {"patterns": [(1, 1, 1, 1)] * 3 + [(0, 0, 0, 0)], "length": 6},
            3,
            "no legal action.*cut.*episode 1, step 3",
        ),
    ],
    ids=["missing on a step", "none legal", "wrong length", "truncated", "cut"],
)
def test_a_mask_the_trainer_cannot_use_is_refused(env_kwargs, max_steps, match, tmp_path):
    trainer = Trainer(
        env=MaskedChoiceEnv(**env_kwargs),
        agent=Recorder(),
        config=_training(tmp_path, max_steps_per_episode=max_steps),
    )
    with pytest.raises(ValueError, match=match):
        trainer.train()


def test_no_legal_action_after_a_termination_is_fine(tmp_path):
    """The default MaskedChoiceEnv reports an all-false mask with its terminating step."""
    agent = Recorder()
    Trainer(env=MaskedChoiceEnv(), agent=agent, config=_training(tmp_path)).train()
    assert not agent.batches[0]["next_action_masks"][-1].any()


def _cartpole(masked: bool) -> gym.Env:
    env = gym.make("CartPole-v1")
    return AllLegalMask(env) if masked else env


ALL_LEGAL_SETTINGS = {PPOAgent: {"rollout_steps": 64}, DQNAgent: {"batch_size": 16,
                      "min_buffer_size": 32, "exploration_steps": 200}}  # fmt: skip


@pytest.mark.parametrize(
    "agent_cls", [RandomAgent, ReinforceAgent, ActorCriticAgent, PPOAgent, DQNAgent]
)
def test_an_all_legal_mask_trains_exactly_as_no_mask(agent_cls, tmp_path):
    """The masked path is the identity when every action is legal: same actions, same weights,
    same metrics, to the bit (two code paths in one process)."""
    runs = []
    for masked in (False, True):
        env = _cartpole(masked)
        env.reset(seed=11)
        agent = agent_cls(
            4, 2, {"seed": 4, "hidden_dim": 8, **ALL_LEGAL_SETTINGS.get(agent_cls, {})}
        )
        trainer = Trainer(
            env=env, agent=agent, config=_training(tmp_path / str(masked), num_episodes=6)
        )
        stats = trainer.train()
        path = tmp_path / f"{masked}.pt"
        agent.save(str(path))
        with np.load(path, allow_pickle=False) as data:
            arrays = {k: data[k] for k in data.files if not k.endswith("action_masks")}
        runs.append((trainer.episode_rewards, stats, arrays))
        env.close()
    (rewards, stats, arrays), (masked_rewards, masked_stats, masked_arrays) = runs
    assert rewards == masked_rewards
    assert stats == masked_stats
    assert arrays.keys() == masked_arrays.keys()
    for key, value in arrays.items():
        np.testing.assert_array_equal(masked_arrays[key], value, err_msg=key)


def test_a_masked_rollout_resumes_from_a_checkpoint_as_if_never_saved(tmp_path):
    env = MaskedChoiceEnv(length=3)
    agent = _agent(PPOAgent, rollout_steps=10)
    trainer = Trainer(env=env, agent=agent, config=_training(tmp_path, num_episodes=2))
    trainer.train()  # 6 of the 10 steps buffered, with their masks
    path = tmp_path / "partial.pt"
    agent.save(str(path))
    resumed = _agent(PPOAgent, rollout_steps=10, seed=9)
    resumed.load(str(path))
    episode = Recorder()
    Trainer(
        env=MaskedChoiceEnv(length=3), agent=episode, config=_training(tmp_path, num_episodes=2)
    ).train()
    for batch in episode.batches:
        assert agent.update(batch) == resumed.update(batch)


# ---------------------------------------------------------------------------
# Exported policies
# ---------------------------------------------------------------------------


def _policy() -> InferencePolicy:
    weight = np.array([[2.0, 1.0, 0.0], [0.0, 1.0, 3.0]])
    return InferencePolicy(layers=(DenseLayer(weight, np.zeros(3), relu=False),), head="argmax")


def test_an_exported_policy_chooses_the_first_largest_legal_output():
    policy = _policy()
    obs = np.array([[1.0, 0.0], [0.0, 1.0]])  # outputs [2, 1, 0] and [0, 1, 3]
    assert policy.act(obs[0]) == 0
    assert policy.act(obs[0], np.array([False, True, True])) == 1
    np.testing.assert_array_equal(
        policy.act(obs, np.array([[False, True, True], [True, True, False]])), [1, 1]
    )


def test_an_exported_policy_refuses_a_mask_with_no_legal_action():
    with pytest.raises(ValueError, match="no legal action"):
        _policy().act(np.array([1.0, 0.0]), np.zeros(3, dtype=bool))


def test_a_continuous_policy_takes_no_mask():
    policy = InferencePolicy(
        layers=(DenseLayer(np.eye(2), np.zeros(2), relu=False),),
        head="clip", action_low=np.full(2, -1.0), action_high=np.full(2, 1.0),
    )  # fmt: skip
    with pytest.raises(ValueError, match="discrete"):
        policy.act(np.zeros(2), np.array([True, False]))


def test_the_exports_check_plays_and_compares_the_masked_policy():
    env = MaskedChoiceEnv(length=6)
    agent = _agent(PPOAgent)
    rollout = greedy_rollout(env, agent, episodes=4, seed=EVAL_SEED)
    assert env.illegal == 0
    assert rollout.action_masks is not None and len(rollout.action_masks) == len(rollout.actions)
    policy = agent.inference_policy()
    assert policy_disagreements(policy, rollout).mismatches == 0
    unmasked = [policy.act(obs.astype(np.float64)) for obs in rollout.observations]
    assert unmasked != rollout.actions, "the check must be one the unmasked argmax would fail"


def test_an_unmasked_rollout_has_no_masks():
    rollout = greedy_rollout(MaskedChoiceEnv(report=False), _agent(PPOAgent), episodes=1, seed=0)
    assert rollout.action_masks is None
