"""Unit tests for the InvertedPendulum-v5 challenge (MuJoCo) and its factory.

Discovery, selection and config reading need no MuJoCo, so they run everywhere (CI included).
Building the environment needs rl-challenges' mujoco extra (./setup.sh): those tests skip without it
(``needs_simulator``, whose reason is this project's install hint), and without it building one fails
at once with that hint.
"""

from __future__ import annotations

import os
import sys

import gymnasium as gym
import numpy as np
import pytest

from benchmark import BenchmarkSettings, run_benchmark
from rl_core.agents import ContinuousRandomAgent, SACAgent, TD3Agent
from rl_core.challenges import discover_challenges, select_challenge
from rl_invertedpendulum.benchmark import InvertedPendulumChallenge
from rl_invertedpendulum.environments import InvertedPendulumEnv, make_env_from_config
from tests.helpers import minimal_config, needs_simulator, needs_video, run_main

ENV_ID = "InvertedPendulum-v5"
needs_mujoco_env = needs_simulator(ENV_ID)
ZERO_FORCE = np.zeros(1, dtype=np.float32)
FULL_FORCE = np.full(1, 3.0, dtype=np.float32)
# A SAC small enough to build, save and play in a test.
SMALL_SAC = {"seed": 0, "hidden_sizes": [8]}

# ---------------------------------------------------------------------------
# Without MuJoCo: discovery, selection, config reading
# ---------------------------------------------------------------------------


def test_invertedpendulum_is_discovered_and_selected_by_its_environment():
    assert discover_challenges()["invertedpendulum"] is InvertedPendulumChallenge
    assert select_challenge(ENV_ID, None) is InvertedPendulumChallenge
    challenge = InvertedPendulumChallenge()
    assert (challenge.key, challenge.name) == ("invertedpendulum", ENV_ID)
    assert challenge.solve_threshold == 950.0, "Gymnasium's reward_threshold"
    assert challenge.default_episodes == 500
    assert challenge.supported_agents == ["random", "sac", "td3"]


@pytest.mark.parametrize(
    "setting",
    [
        {"action_noise_std": 0.1},
        {"action_noise_prob": 0.1},
        {"domain_randomization": {"g": [9, 10]}},
        {"reset_noise_scale": 0.1},
    ],
)
def test_an_unsupported_environment_setting_is_refused_before_anything_is_built(setting):
    (name,) = setting
    with pytest.raises(ValueError, match=name):
        make_env_from_config(setting)


@pytest.mark.parametrize("module", ["mujoco", "imageio"])
def test_without_mujoco_building_the_environment_names_this_projects_install(monkeypatch, module):
    """Gymnasium's own hint (pip install "gymnasium[mujoco]") installs outside the lock, and
    without imageio Gymnasium fails inside its renderer with a bare ModuleNotFoundError."""
    monkeypatch.setitem(sys.modules, module, None)  # importing it now fails, installed or not
    with pytest.raises(
        ImportError, match=rf"^{ENV_ID} needs MuJoCo.*rl-challenges\[mujoco\].*requirements-lock"
    ):
        InvertedPendulumEnv(seed=0)


# ---------------------------------------------------------------------------
# With MuJoCo: the environment
# ---------------------------------------------------------------------------


@needs_mujoco_env
def test_the_pendulum_observes_four_values_and_takes_one_force_within_three():
    env = make_env_from_config({"seed": 1})
    try:
        assert env.observation_space.shape == (4,)
        assert env.action_space == gym.spaces.Box(-3.0, 3.0, (1,), np.float32)
        obs, _ = env.reset()
        assert obs.shape == (4,) and obs.dtype == np.float64 and np.isfinite(obs).all()
        assert env.max_episode_steps == 1000, "Gymnasium's limit is the default"
    finally:
        env.close()


@needs_mujoco_env
def test_the_wrapper_built_directly_also_defaults_to_gymnasiums_1000_steps():
    env = InvertedPendulumEnv()
    try:
        assert env.max_episode_steps == 1000
    finally:
        env.close()


@needs_mujoco_env
def test_full_force_tips_the_pole_and_terminates_with_no_reward_for_the_fall():
    """With seed 0 a constant +3 tips the pole past 0.2 rad on the third step (Gymnasium 1.4, v5):
    a fall terminates, so the replay buffer stores it without bootstrapping, and v5 gives the
    falling step no reward."""
    env = make_env_from_config({"seed": 0})
    try:
        env.reset()
        rewards, terminated, truncated = [], False, False
        while not (terminated or truncated):
            _, reward, terminated, truncated, _ = env.step(FULL_FORCE)
            rewards.append(reward)
        assert (terminated, truncated) == (True, False), "a fall ends the episode, not the limit"
        assert rewards == [1.0, 1.0, 0.0], "+1 a step while upright, nothing for the fall"
        assert abs(env.reset()[0][1]) < 0.2, "a new episode starts upright"
    finally:
        env.close()


@needs_mujoco_env
def test_the_step_limit_truncates_the_episode():
    env = make_env_from_config({"seed": 3, "max_episode_steps": 5})
    try:
        env.reset()
        flags = [env.step(ZERO_FORCE)[2:4] for _ in range(5)]
        assert flags[-1] == (False, True), "the fifth step is cut at the limit"
        assert not any(any(flag) for flag in flags[:-1])
    finally:
        env.close()


@needs_mujoco_env
def test_the_same_seed_gives_the_same_start_and_another_seed_another():
    first, again, other = (make_env_from_config({"seed": s}) for s in (5, 5, 6))
    try:
        start = first.reset()[0]
        np.testing.assert_array_equal(start, again.reset()[0])
        assert not np.array_equal(start, other.reset()[0]), "another seed, another start"
    finally:
        for env in (first, again, other):
            env.close()


@needs_mujoco_env
def test_observation_noise_is_applied():
    """Noise on top of the same start state: every value moves, by much less than a different
    start would (std 0.1, so beyond 1 is a ten-sigma draw)."""
    clean = make_env_from_config({"seed": 4})
    noisy = make_env_from_config({"seed": 4, "obs_noise_std": 0.1})
    try:
        difference = np.abs(noisy.reset()[0] - clean.reset()[0])
        assert (difference > 0.0).all(), "every observed value should carry noise"
        assert (difference < 1.0).all(), "the noise should sit on the same seeded state"
    finally:
        clean.close()
        noisy.close()


@needs_mujoco_env
def test_mask_velocity_hides_the_cart_and_pole_speeds_only():
    """[x, θ, ẋ, θ̇]: the speeds are entries 2 and 3. After a push they are far from zero."""
    clean = make_env_from_config({"seed": 2})
    masked = make_env_from_config({"seed": 2, "mask_velocity": True})
    try:
        clean.reset()
        masked.reset()
        seen = clean.step(FULL_FORCE)[0]
        hidden = masked.step(FULL_FORCE)[0]
        np.testing.assert_array_equal(hidden[2:], [0.0, 0.0])
        np.testing.assert_array_equal(hidden[:2], seen[:2])
        assert (np.abs(seen[2:]) > 0.1).all(), "the pushed cart and pole are moving"
    finally:
        clean.close()
        masked.close()


# ---------------------------------------------------------------------------
# With MuJoCo: the challenge's agents and the scripts
# ---------------------------------------------------------------------------


@needs_mujoco_env
@pytest.mark.parametrize(
    ("agent_type", "expected_class", "budget"),
    [
        ("random", ContinuousRandomAgent, 50_000),
        ("sac", SACAgent, 150_000),
        ("td3", TD3Agent, 150_000),
    ],
)
def test_setup_run_builds_each_agent_from_its_committed_config(agent_type, expected_class, budget):
    env, agent, training = InvertedPendulumChallenge().setup_run(agent_type, 1, episodes=None)
    try:
        assert type(agent) is expected_class, f"{agent_type} should build its NumPy class"
        assert (agent.observation_dim, agent.action_dim) == (4, 1)
        assert training["total_steps"] == budget
        assert training["max_steps_per_episode"] == 1000, "the trainer must not cut at 500"
        assert env.max_episode_steps == 1000
        action = agent.select_action(env.reset()[0], training=True)
        assert env.action_space.contains(np.asarray(action, dtype=env.action_space.dtype))
    finally:
        env.close()


@needs_mujoco_env
def test_the_agent_gets_the_environments_bounds_without_changing_the_callers_dict():
    """The force is bounded by ±3, not the agents' default ±1: an agent that kept its default
    could push with a third of the force the task allows."""
    challenge = InvertedPendulumChallenge()
    env = challenge.make_env({"seed": 0}, render_mode=None)
    agent_config = dict(SMALL_SAC)
    try:
        agent = challenge.make_agent("sac", agent_config, env)
    finally:
        env.close()
    np.testing.assert_allclose(agent.action_low, [-3.0])
    np.testing.assert_allclose(agent.action_high, [3.0])
    assert agent_config == SMALL_SAC, "make_agent must not write the bounds into the caller's dict"


@needs_mujoco_env
@needs_video
@pytest.mark.usefixtures("mujoco_gl")
def test_record_renders_an_invertedpendulum_episode_to_video(tmp_path, monkeypatch):
    """rgb_array rendering goes through MuJoCo's offscreen GL context (EGL here); a SAC checkpoint
    loads and plays its deterministic action."""
    checkpoint = str(tmp_path / "agent.pt")
    SACAgent(observation_dim=4, action_dim=1, config=dict(SMALL_SAC)).save(checkpoint)
    config = minimal_config(
        tmp_path,
        environment={"name": ENV_ID, "max_episode_steps": 30},
        agent={"type": "sac", "config": dict(SMALL_SAC)},
    )
    video_dir = tmp_path / "videos"
    run_main(
        ["--config", config, "--agent-type", "sac", "--checkpoint", checkpoint]
        + ["--episodes", "1", "--video-dir", str(video_dir)],
        monkeypatch,
        module="record",
    )
    assert os.listdir(video_dir) == ["invertedpendulum-playback-full.mp4"]


@needs_mujoco_env
def test_the_benchmark_runs_the_random_agent_and_reports_the_threshold(tmp_path):
    report = tmp_path / "report.md"
    result = run_benchmark(
        challenge_name="invertedpendulum",
        settings=BenchmarkSettings(
            agents=("random",), seeds=(1,), episodes=2, eval_episodes=1, output_dir=str(tmp_path)
        ),
        report_path=str(report),
        save_plot=False,
    )
    assert result["challenge"] == ENV_ID
    assert result["summary"]["random"]["runs"] == 1
    assert "average reward >= 950" in report.read_text(encoding="utf-8")
