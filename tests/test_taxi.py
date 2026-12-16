"""Unit tests for the Taxi-v4 environment wrapper, its factories and its challenge: the first
challenge whose environment reports which actions are legal (``info["action_mask"]``)."""

from __future__ import annotations

import os
import tomllib
from collections import deque
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest

from rl_core.agents import DQNAgent, PPOAgent, RandomAgent
from rl_core.challenges import discover_challenges, select_challenge
from rl_core.environments import ACTION_MASK_KEY
from rl_core.training.trainer import Trainer
from rl_taxi.benchmark import TaxiChallenge
from rl_taxi.environments import TaxiEnv, make_env, make_env_from_config
from tests.helpers import minimal_config, needs_pygame, needs_video, run_main

STATES, ACTIONS = 500, 6
PICKUP, DROPOFF = 4, 5


def _state(env: TaxiEnv) -> int:
    """Gymnasium's own state index, behind the one-hot."""
    return int(env.env.unwrapped.s)


def _shortest_delivery(env: TaxiEnv) -> list[int]:
    """The fewest actions from the current state to the drop-off, by breadth-first search over
    Gymnasium's (deterministic) transition table."""
    table = env.env.unwrapped.P
    start = _state(env)
    paths: dict[int, list[int]] = {start: []}
    queue = deque([start])
    while queue:
        state = queue.popleft()
        for action in range(ACTIONS):
            (_, next_state, _, terminated) = table[state][action][0]
            if terminated:
                return [*paths[state], action]
            if next_state not in paths:
                paths[next_state] = [*paths[state], action]
                queue.append(next_state)
    raise AssertionError("every Taxi start state can reach its destination")


# --- The wrapper ------------------------------------------------------------------------------------


def test_taxi_env_observes_the_one_hot_of_gymnasiums_state():
    env = TaxiEnv(seed=0)
    try:
        assert env.observation_space == gym.spaces.Box(0.0, 1.0, (STATES,), np.float32), (
            "the agent sees a 500-entry one-hot, as gym.spaces.flatdim(Discrete(500)) sizes it"
        )
        assert env.action_space == gym.spaces.Discrete(ACTIONS), "S, N, E, W, pickup, drop-off"
        obs, _ = env.reset()
        for action in (0, 1, 2, 3):
            assert obs.dtype == np.float32 and obs.shape == (STATES,)
            expected = np.zeros(STATES, dtype=np.float32)
            expected[_state(env)] = 1.0
            np.testing.assert_array_equal(
                obs, expected, err_msg="exactly one 1, at Gymnasium's state index"
            )
            obs, *_ = env.step(action)
    finally:
        env.close()


def test_taxi_env_reports_gymnasiums_action_mask_by_default():
    env = TaxiEnv(seed=1)
    try:
        assert env.action_mask is True, "Taxi reports its mask by default, as Gymnasium does"
        _, info = env.reset()
        for action in (0, 0, 3, 1, 2):
            expected = env.env.unwrapped.action_mask(_state(env))
            np.testing.assert_array_equal(
                info[ACTION_MASK_KEY], expected, err_msg="the mask of the observation just returned"
            )
            *_, info = env.step(action)
    finally:
        env.close()


def test_taxi_env_without_its_mask_reports_none_and_plays_the_same_episode():
    """The switch removes the key and nothing else: same seed and actions, same episode."""
    masked, unmasked = TaxiEnv(seed=2), TaxiEnv(seed=2, action_mask=False)
    try:
        masked_obs, masked_info = masked.reset()
        obs, info = unmasked.reset()
        assert ACTION_MASK_KEY in masked_info
        assert ACTION_MASK_KEY not in info, "action_mask=False must hide the mask on reset"
        np.testing.assert_array_equal(obs, masked_obs)
        for action in [PICKUP, DROPOFF, 0, 1, 2, 3, 0, PICKUP]:
            *masked_step, masked_info = masked.step(action)
            *step, info = unmasked.step(action)
            assert ACTION_MASK_KEY not in info, "action_mask=False must hide the mask on step"
            np.testing.assert_array_equal(step[0], masked_step[0])
            assert step[1:] == masked_step[1:], "rewards and episode ends must not change"
    finally:
        masked.close()
        unmasked.close()


def test_taxi_env_truncates_at_its_step_limit_as_no_delivery():
    env = TaxiEnv(seed=0, max_episode_steps=5)
    try:
        env.reset()
        rewards = []
        for _ in range(4):
            _, reward, terminated, truncated, info = env.step(DROPOFF)
            rewards.append(reward)
            assert not (terminated or truncated), "the limit cuts at step 5, not before"
        _, reward, terminated, truncated, info = env.step(DROPOFF)
        assert truncated and not terminated, "a time-limit cut is a truncation"
        assert info["is_success"] is False, "an episode cut by the limit delivered no one"
        assert info["episode"] == {"steps": 5, "reward": sum(rewards) + reward}
        assert reward == -10.0, "a drop-off with no passenger aboard is illegal"
    finally:
        env.close()


@pytest.mark.parametrize("seed", [0, 7, 42])
def test_taxi_env_delivery_terminates_with_twenty_and_success(seed):
    env = TaxiEnv(seed=seed)
    try:
        _, info = env.reset()
        path = _shortest_delivery(env)
        for action in path[:-1]:
            assert info[ACTION_MASK_KEY][action] == 1, "the shortest path takes legal actions"
            _, reward, terminated, _, info = env.step(action)
            assert reward == -1.0 and not terminated
            assert info["is_success"] is False, "no delivery yet"
        _, reward, terminated, truncated, info = env.step(path[-1])
        assert (reward, terminated, truncated) == (20.0, True, False), "the drop-off pays +20"
        assert info["is_success"] is True, "a terminated Taxi episode is a delivery"
        assert info["episode"]["reward"] == 21.0 - len(path), "-1 per step, then +20"
    finally:
        env.close()


def test_taxi_env_adds_observation_noise_after_the_one_hot():
    noisy, twin = TaxiEnv(seed=3, obs_noise_std=0.1), TaxiEnv(seed=3, obs_noise_std=0.1)
    clean = TaxiEnv(seed=3)
    try:
        noisy_obs, _ = noisy.reset()
        twin_obs, _ = twin.reset()
        clean_obs, _ = clean.reset()
        assert noisy_obs.dtype == np.float32
        assert np.all(noisy_obs != clean_obs), "every entry of the one-hot gets noise"
        assert int(np.argmax(noisy_obs)) == _state(noisy), "small noise keeps the state readable"
        np.testing.assert_array_equal(noisy_obs, twin_obs, err_msg="the noise follows the seed")
        assert np.std(noisy_obs - clean_obs) == pytest.approx(0.1, rel=0.2)
    finally:
        for env in (noisy, twin, clean):
            env.close()


def test_taxi_env_schedules_its_observation_noise_between_episodes():
    env = TaxiEnv(seed=4, obs_noise_std=0.2)
    try:
        assert env.scheduled_settings() == {"obs_noise_std": 0.2}
        env.apply_settings({"obs_noise_std": 0.0})
        obs, _ = env.reset()
        assert np.count_nonzero(obs) == 1, "noise 0 gives the exact one-hot again"
    finally:
        env.close()


def test_taxi_env_refuses_an_environment_without_discrete_states():
    with pytest.raises(ValueError, match="Discrete"):
        TaxiEnv(env_name="CartPole-v1")


def test_taxi_env_names_the_gymnasium_it_needs_when_taxi_v4_is_missing(monkeypatch):
    """Gymnasium registers Taxi-v4 from 1.3.0; the floor stays 1.0 (maintainer's decision,
    2026-12-16), so an older Gymnasium gets this message instead of an unknown-version error."""

    def no_taxi_v4(env_id):
        raise gym.error.VersionNotFound(f"Environment version `v4` for environment `{env_id}`")

    monkeypatch.setattr(gym, "spec", no_taxi_v4)
    with pytest.raises(ImportError, match=r"Taxi-v4 needs Gymnasium 1\.3"):
        TaxiEnv()


def test_taxi_env_refuses_an_action_mask_that_is_not_a_boolean():
    with pytest.raises(ValueError, match="action_mask"):
        TaxiEnv(action_mask="no")


def test_taxi_env_renders_the_map_as_text():
    env = TaxiEnv(seed=0, render_mode="ansi")
    try:
        env.reset()
        assert "R" in env.render() and "G" in env.render(), "the four stands are on the map"
    finally:
        env.close()


@needs_pygame
@pytest.mark.usefixtures("clear_sdl")
def test_taxi_env_renders_rgb_frames_through_pygame(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    env = TaxiEnv(seed=0, render_mode="rgb_array")
    try:
        env.reset()
        frame = env.render()
        assert frame.ndim == 3 and frame.shape[2] == 3, "an RGB image, for record.py's video"
    finally:
        env.close()


def test_the_toy_text_extra_brings_pygame_ce():
    """Taxi's frames need pygame-ce; rl-challenges names it in its toy-text extra (maintainer's
    decision, 2026-12-16), at the floor the box2d extra already holds."""
    pyproject = (
        Path(__file__).resolve().parents[1] / "packages" / "rl-challenges" / "pyproject.toml"
    )
    extras = tomllib.loads(pyproject.read_text())["project"]["optional-dependencies"]
    assert extras["toy-text"] == ["pygame-ce>=2.1.3"]


def _optimal_returns(env: TaxiEnv) -> np.ndarray:
    """Each state's best undiscounted return, by value iteration over Gymnasium's (deterministic)
    transition table."""
    table = env.env.unwrapped.P
    values = np.zeros(STATES)
    while True:
        updated = np.array(
            [
                max(
                    r + (0.0 if done else values[s2])
                    for (_, s2, r, done) in (t[0] for t in row.values())
                )
                for row in (table[s] for s in range(STATES))
            ]
        )
        if np.array_equal(updated, values):
            return values
        values = updated


def test_the_best_possible_taxi_average_is_below_gymnasiums_threshold():
    """Why the threshold is 7, not the 8 Gymnasium registers: the optimal policy averages 7.93 over
    Taxi-v4's 300 start states (its 'optimum = 8.46' is gym Taxi-v2's map, before the 2019 map
    correction added a wall). The start states are uniform, so the mean is the expected return."""
    env = TaxiEnv()
    try:
        starts = np.flatnonzero(env.env.unwrapped.initial_state_distrib)
        best = _optimal_returns(env)[starts]
    finally:
        env.close()
    assert len(starts) == 300, "passenger at a stand, destination another stand, taxi anywhere"
    assert best.mean() == pytest.approx(7.93), "the optimum the threshold is set against"
    assert best.mean() < 8.0, "Gymnasium's registered threshold is above the best average"
    assert best.mean() - TaxiChallenge().solve_threshold < 1.0, "7 is within a step of optimal"


# --- Factories --------------------------------------------------------------------------------------


def test_taxi_factories_build_the_wrapper_with_defaults():
    from_config = make_env_from_config({"name": "Taxi-v4", "seed": 1})
    direct = make_env(seed=1)
    try:
        for env in (from_config, direct):
            assert isinstance(env, TaxiEnv)
            assert env.env.spec.max_episode_steps == 200, "Taxi-v4's 200-step limit"
            assert env.action_mask is True and env.obs_noise_std == 0.0
        np.testing.assert_array_equal(from_config.reset()[0], direct.reset()[0])
    finally:
        from_config.close()
        direct.close()


def test_taxi_config_passes_its_mask_switch_and_noise_to_the_wrapper():
    env = make_env_from_config(
        {"name": "Taxi-v4", "seed": 1, "action_mask": False, "obs_noise_std": 0.05}
    )
    try:
        assert (env.action_mask, env.obs_noise_std) == (False, 0.05)
        assert ACTION_MASK_KEY not in env.reset()[1]
    finally:
        env.close()


def test_taxi_config_treats_null_values_as_the_defaults():
    env = make_env_from_config(
        {"name": None, "max_episode_steps": None, "action_mask": None, "obs_noise_std": None}
    )
    try:
        assert env.env.spec.id == "Taxi-v4"
        assert env.env.spec.max_episode_steps == 200
        assert env.action_mask is True, "null in YAML should mean the default: masked"
    finally:
        env.close()


@pytest.mark.parametrize(
    "unsupported",
    [
        {"frame_stack": 4},
        {"frame_deltas": True},
        {"mask_velocity": True},
        {"action_noise_prob": 0.1},
        {"domain_randomization": {"gravity": [9.0, 10.0]}},
    ],
)
def test_taxi_config_rejects_settings_it_does_not_support(unsupported):
    """A frame stack of a fully observed state, a velocity mask or physics noise must not be
    silently ignored."""
    with pytest.raises(ValueError, match=next(iter(unsupported))):
        make_env_from_config({"name": "Taxi-v4", **unsupported})


@pytest.mark.parametrize(
    "neutral", [{"frame_stack": None}, {"mask_velocity": False}, {"action_noise_prob": 0.0}]
)
def test_taxi_config_accepts_unsupported_settings_left_off(neutral):
    make_env_from_config({"name": "Taxi-v4", **neutral}).close()


# --- The challenge ----------------------------------------------------------------------------------


def test_taxi_challenge_is_discovered_and_selected_by_its_environment():
    assert discover_challenges()["taxi"] is TaxiChallenge
    assert select_challenge("Taxi-v4", None) is TaxiChallenge
    challenge = TaxiChallenge()
    assert challenge.name == "Taxi-v4"
    assert challenge.solve_threshold == 7.0, (
        "7, not Gymnasium's 8: the optimal policy averages 7.93 from Taxi-v4's start states "
        "(maintainer's decision, 2026-12-16)"
    )
    assert challenge.supported_agents == ["dqn", "ppo", "random"]


@pytest.mark.parametrize(
    ("agent_type", "agent_class"),
    [("random", RandomAgent), ("dqn", DQNAgent), ("ppo", PPOAgent)],
)
def test_taxi_setup_run_builds_each_agent_from_its_committed_config(agent_type, agent_class):
    env, agent, training = TaxiChallenge().setup_run(agent_type, seed=1, episodes=3)
    try:
        assert isinstance(env, TaxiEnv)
        assert env.action_mask is True, "the challenge's committed configs are the masked ones"
        assert type(agent) is agent_class
        assert (agent.observation_dim, agent.action_dim) == (STATES, ACTIONS)
        assert training["num_episodes"] == 3
    finally:
        env.close()


class _ActionSpy:
    """Wraps a Taxi environment's ``step`` and records each action with the mask it was taken
    under, and each reward."""

    def __init__(self, env: TaxiEnv) -> None:
        self.env, self.taken, self.rewards = env, [], []
        self._reset, self._step = env.reset, env.step
        self._mask = None
        env.reset, env.step = self.reset, self.step

    def reset(self, *args, **kwargs):
        obs, info = self._reset(*args, **kwargs)
        self._mask = self.env.env.unwrapped.action_mask(_state(self.env))
        return obs, info

    def step(self, action):
        self.taken.append((int(action), self._mask))
        result = self._step(action)
        self.rewards.append(result[1])
        self._mask = self.env.env.unwrapped.action_mask(_state(self.env))
        return result


def _train_briefly(agent_type: str, action_mask: bool) -> _ActionSpy:
    """Three short episodes of the committed config, with the mask on or off."""
    challenge = TaxiChallenge()
    config = challenge.load_run_config(agent_type, seed=1, episodes=3)
    config["environment"].update(action_mask=action_mask, max_episode_steps=60)
    config["training"].update(max_steps_per_episode=60)
    if agent_type == "dqn":  # past warm-up and exploration, so greedy masked choices are made too
        config["agent"]["config"].update(exploration_steps=50)
    env = challenge.make_env(config["environment"], render_mode=None)
    agent = challenge.make_agent(agent_type, config["agent"]["config"], env)
    spy = _ActionSpy(env)
    try:
        Trainer(env=env, agent=agent, config=config["training"]).train()
    finally:
        env.close()
    return spy


@pytest.mark.parametrize("agent_type", ["random", "dqn", "ppo"])
def test_a_masked_taxi_run_takes_only_legal_actions(agent_type):
    spy = _train_briefly(agent_type, action_mask=True)
    assert len(spy.taken) >= 3, "three episodes were played"
    illegal = [(action, mask) for action, mask in spy.taken if not mask[action]]
    assert illegal == [], f"{agent_type} chose actions its mask forbids: {illegal[:3]}"
    assert -10.0 not in spy.rewards, "a masked run never pays for an illegal pickup or drop-off"


def test_an_unmasked_taxi_run_takes_illegal_actions():
    """The same run without the mask: the agent is not told, so it pays -10 (the check above is
    not true of every Taxi run by chance)."""
    spy = _train_briefly("random", action_mask=False)
    assert any(not mask[action] for action, mask in spy.taken)
    assert -10.0 in spy.rewards


def test_train_py_trains_on_taxi_with_a_mask(tmp_path, monkeypatch):
    path = minimal_config(
        tmp_path,
        environment={"name": "Taxi-v4", "max_episode_steps": 20},
        training={"num_episodes": 2},
        agent={"type": "dqn", "config": {"seed": 0, "min_buffer_size": 8, "batch_size": 8}},
    )

    run_main(["--config", path], monkeypatch)

    assert list((tmp_path / "logs" / "taxi" / "dqn").glob("metrics_*.jsonl")), (
        "train.py should log the Taxi run under logs/taxi/dqn"
    )


@needs_pygame
@needs_video
@pytest.mark.usefixtures("clear_sdl")
def test_record_renders_a_masked_taxi_episode_to_video(tmp_path, monkeypatch):
    """Videos are in scope (maintainer's decision, 2026-12-16): a DQN checkpoint plays a masked
    episode through record.py."""
    checkpoint = str(tmp_path / "agent.pt")
    DQNAgent(observation_dim=STATES, action_dim=ACTIONS, config={"seed": 0}).save(checkpoint)
    config = minimal_config(
        tmp_path,
        environment={"name": "Taxi-v4", "max_episode_steps": 10},
        agent={"type": "dqn", "config": {"seed": 0}},
    )
    video_dir = tmp_path / "videos"
    run_main(
        ["--config", config, "--checkpoint", checkpoint, "--episodes", "1"]
        + ["--video-dir", str(video_dir)],
        monkeypatch,
        module="record",
    )
    assert os.listdir(video_dir) == ["taxi-playback-full.mp4"]
