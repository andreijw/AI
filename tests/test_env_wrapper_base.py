"""The shared environment wrapper base (rl_core.environments.BaseEnvWrapper).

Seeding, the challenge-specific noise and domain randomization are covered for both challenges in
``tests/test_env_seeding.py``, ``tests/test_environment.py`` and ``tests/test_pendulum.py``. This file
checks the contract a challenge wrapper builds on: the action hook, the order of the reset steps,
observation noise and the defaults a subclass need not override.
"""

import importlib.util
import re
import sys

import gymnasium as gym
import numpy as np
import pytest

from rl_core.environments import BaseEnvWrapper, checked_range, missing_simulator, uses_box2d
from rl_core.seeding import WRAPPER_STREAM, derive_rng


class _ActionLog(gym.Wrapper):
    """Records the actions the inner environment receives."""

    def __init__(self, env):
        super().__init__(env)
        self.actions = []

    def step(self, action):
        self.actions.append(action)
        return self.env.step(action)


class _Plain(BaseEnvWrapper):
    """A wrapper that overrides nothing but its constructor."""

    def __init__(self, seed=None, obs_noise_std=0.0, max_episode_steps=5):
        super().__init__("CartPole-v1", None, max_episode_steps, seed, obs_noise_std)
        self._make_env()


class _Hooked(_Plain):
    """Flips every action and records the order of the hooks."""

    def __init__(self, **kwargs):
        self.calls = []
        super().__init__(**kwargs)

    def _prepare_action(self, action):
        self.calls.append(("prepare", action))
        return 1 - action

    def _apply_domain_randomization(self):
        self.calls.append("randomize")

    def _add_observation_noise(self, obs):
        self.calls.append("noise")
        return super()._add_observation_noise(obs)


def test_the_prepared_action_reaches_the_inner_environment():
    env = _Hooked(seed=0)
    log = _ActionLog(env.env)
    env.wrap_env(log)
    env.reset()
    env.step(0)
    env.step(1)
    assert log.actions == [1, 0]
    assert ("prepare", 0) in env.calls and ("prepare", 1) in env.calls
    env.close()


def test_reset_randomizes_before_adding_observation_noise():
    env = _Hooked(seed=0)
    env.reset()
    assert env.calls == ["randomize", "noise"]
    env.close()


def test_observation_noise_changes_the_observation_and_keeps_its_dtype():
    clean, noisy = _Plain(seed=3), _Plain(seed=3, obs_noise_std=0.1)
    clean_obs, _ = clean.reset()
    noisy_obs, _ = noisy.reset()
    assert noisy_obs.dtype == clean_obs.dtype == np.float32
    assert not np.array_equal(noisy_obs, clean_obs)
    clean.close()
    noisy.close()


def test_a_wrapper_without_overrides_plays_an_episode_and_reports_it():
    env = _Plain(seed=1, max_episode_steps=3)
    env.reset()
    total, done, info = 0.0, False, {}
    while not done:
        _, reward, terminated, truncated, info = env.step(0)
        assert isinstance(reward, float)
        total += reward
        done = terminated or truncated
    # Pushing left from a seeded start lasts longer than three steps, so the time limit ends it.
    assert info["episode"] == {"steps": 3, "reward": total}
    assert env.episode_steps == 3
    env.close()


def test_spaces_and_metadata_are_the_inner_environments():
    env = _Plain()
    assert env.metadata is env.env.metadata  # vector environments write into this dict
    assert env.action_space is env.env.action_space
    assert env.observation_space is env.env.observation_space
    env.close()


def test_the_constructor_seed_seeds_the_action_space():
    env = _Plain(seed=5)
    reference = gym.spaces.Discrete(2, seed=5)
    assert [env.action_space.sample() for _ in range(32)] == [reference.sample() for _ in range(32)]
    env.close()


@pytest.mark.parametrize("bad", [-1.0, float("nan"), float("inf")])
def test_observation_noise_must_be_finite_and_non_negative(bad):
    with pytest.raises(ValueError, match="obs_noise_std must be a finite, non-negative number"):
        _Plain(obs_noise_std=bad)


def test_checked_range_returns_floats():
    assert checked_range("gravity", 8, 12.5) == (8.0, 12.5)
    assert checked_range("gravity", 9.8, 9.8) == (9.8, 9.8)  # a range of one value pins it
    assert all(type(bound) is float for bound in checked_range("gravity", 8, 12))


@pytest.mark.parametrize(
    "low,high,message",
    [
        ("8", 12.0, "must contain numeric values"),
        (8.0, float("inf"), "must use finite values"),
        (12.0, 8.0, "has min > max"),
    ],
)
def test_checked_range_rejects_bad_ranges_naming_the_parameter(low, high, message):
    with pytest.raises(ValueError, match=f"range for 'gravity' {message}"):
        checked_range("gravity", low, high)


class _ProbeEnv(gym.Env):
    """Reads ``gain`` in ``reset`` and keeps what it saw; ``option`` is a make() keyword."""

    observation_space = gym.spaces.Box(-1.0, 1.0, (1,), np.float32)
    action_space = gym.spaces.Discrete(2)

    def __init__(self, render_mode=None, option="default"):
        self.option = option
        self.gain = -1.0
        self.gains_seen = []

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.gains_seen.append(self.gain)
        return np.zeros(1, np.float32), {}

    def step(self, action):
        return np.zeros(1, np.float32), 0.0, False, False, {}


gym.register("ProbeEnv-v0", entry_point=_ProbeEnv)


class _Randomized(BaseEnvWrapper):
    """Draws ``gain`` from the wrapper generator at the start of each episode."""

    def __init__(self, seed=None, **make_kwargs):
        super().__init__("ProbeEnv-v0", None, 5, seed, 0.0)
        self._make_env(**make_kwargs)

    def _apply_domain_randomization(self):
        self.env.unwrapped.gain = float(self._np_random.uniform(1.0, 2.0))


def test_the_inner_reset_sees_the_gain_drawn_for_its_own_episode():
    env = _Randomized(seed=7)
    for _ in range(3):
        env.reset()
    rng = derive_rng(7, WRAPPER_STREAM)
    drawn = [float(rng.uniform(1.0, 2.0)) for _ in range(3)]
    assert env.env.unwrapped.gains_seen == drawn
    env.close()


def test_a_reset_seed_restarts_the_draws_the_inner_reset_sees():
    env = _Randomized(seed=7)
    env.reset()
    env.reset(seed=3)
    expected = float(derive_rng(3, WRAPPER_STREAM).uniform(1.0, 2.0))
    assert env.env.unwrapped.gains_seen[-1] == expected
    env.close()


def test_extra_make_keywords_reach_gym_make():
    custom, default = _Randomized(option="custom"), _Randomized()
    assert custom.env.unwrapped.option == "custom"
    assert default.env.unwrapped.option == "default"
    custom.close()
    default.close()


class _Box2DPlain(BaseEnvWrapper):
    """A wrapper on one of Gymnasium's Box2D environments that overrides nothing else."""

    def __init__(self, env_name):
        super().__init__(env_name, None, 5, 0, 0.0)
        self._make_env()


@pytest.mark.parametrize("env_name", ["LunarLander-v3", "BipedalWalker-v3", "CarRacing-v3"])
def test_without_box2d_a_box2d_environment_names_it_and_this_projects_install(
    monkeypatch, env_name
):
    """Any wrapper on a Box2D environment, by its registered entry point, gets the hint that
    works on the Jetson (./setup.sh builds box2d-py), not Gymnasium's own."""
    monkeypatch.setitem(sys.modules, "Box2D", None)  # import Box2D now fails, installed or not
    with pytest.raises(ImportError, match=rf"^{env_name} needs Box2D: run \./setup\.sh.*box2d-py"):
        _Box2DPlain(env_name)


def test_an_id_the_registry_does_not_know_is_left_to_gym_make():
    """``gym.make`` also takes "module:Env-vN" ids; the Box2D check must not refuse what it would
    accept, nor turn its own error into a different one."""
    assert uses_box2d("gymnasium.envs.box2d:LunarLander-v3") is False
    assert uses_box2d("NoSuchEnv-v0") is False


def test_without_box2d_an_environment_that_does_not_use_it_still_builds(monkeypatch):
    monkeypatch.setitem(sys.modules, "Box2D", None)
    env = _Plain(seed=0)
    try:
        assert env.reset()[0].shape == (4,), "CartPole needs no Box2D"
    finally:
        env.close()


def test_the_box2d_install_hint_names_no_version_and_setup_builds_the_locked_one():
    """box2d-py's version is defined once, in requirements-lock.txt: setup.sh builds it with the lock
    as constraints, so the extras installed afterwards keep that build, and the hint names no
    version that could fall behind. (A Dependabot bump of one copy alone left them apart, 2026-11.)"""
    import re
    from pathlib import Path

    from rl_core.environments.base_env import BOX2D_INSTALL_HINT

    root = Path(__file__).resolve().parents[1]
    setup = (root / "setup.sh").read_text(encoding="utf-8")
    assert re.search(r"--no-binary box2d-py \\\n\s+box2d-py \"\$\{lock\[@\]\}\"", setup)
    assert not re.search(r"\d+\.\d+", BOX2D_INSTALL_HINT), "the hint names no version"
    assert "requirements-lock.txt" in BOX2D_INSTALL_HINT


# ---------------------------------------------------------------------------
# missing_simulator: the one table of what each simulator needs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("env_name", ["CartPole-v1", "Pendulum-v1", "NoSuchEnv-v0"])
def test_an_environment_without_a_simulator_extra_misses_nothing(monkeypatch, env_name):
    """Classic control needs no extra, and an unknown id is left to ``gym.make``, even with every
    simulator module unavailable."""
    for module in ("Box2D", "mujoco", "imageio"):
        monkeypatch.setitem(sys.modules, module, None)
    assert missing_simulator(env_name) is None


@pytest.mark.parametrize(
    ("env_name", "module", "pattern"),
    [
        ("LunarLander-v3", "Box2D", r"^LunarLander-v3 needs Box2D: run \./setup\.sh"),
        ("InvertedPendulum-v5", "mujoco", r"^InvertedPendulum-v5 needs MuJoCo"),
        ("InvertedPendulum-v5", "imageio", r"^InvertedPendulum-v5 needs MuJoCo"),
        ("InvertedDoublePendulum-v5", "mujoco", r"^InvertedDoublePendulum-v5 needs MuJoCo"),
        ("Hopper-v5", "imageio", r"^Hopper-v5 needs MuJoCo"),
        ("HalfCheetah-v5", "mujoco", r"^HalfCheetah-v5 needs MuJoCo"),
        ("Reacher-v5", "imageio", r"^Reacher-v5 needs MuJoCo"),
    ],
)
def test_a_missing_simulator_module_gives_this_projects_install_hint(
    monkeypatch, env_name, module, pattern
):
    """Box2D's environments need Box2D; Gymnasium's MuJoCo ones need mujoco and imageio (every
    MuJoCo make imports its renderer), by the registered entry point."""
    monkeypatch.setitem(sys.modules, module, None)  # importing it now fails, installed or not
    hint = missing_simulator(env_name)
    assert hint is not None and re.search(pattern, hint), (
        f"{module} missing should be named: {hint}"
    )


def _only_missing(monkeypatch, missing):
    """Make ``importlib.util.find_spec`` report ``missing`` absent and every other module present,
    whatever is installed here (CI has neither Box2D nor MuJoCo)."""
    found = object()
    monkeypatch.setattr(
        importlib.util, "find_spec", lambda name, *args: None if name == missing else found
    )


def test_a_mujoco_environment_does_not_ask_for_box2d(monkeypatch):
    _only_missing(monkeypatch, "Box2D")
    assert missing_simulator("InvertedPendulum-v5") is None


def test_a_box2d_environment_does_not_ask_for_imageio(monkeypatch):
    _only_missing(monkeypatch, "imageio")
    assert missing_simulator("LunarLander-v3") is None


def test_the_mujoco_install_hint_names_the_extra_and_the_lock_and_no_version():
    from rl_core.environments.base_env import MUJOCO_INSTALL_HINT

    assert not re.search(r"\d+\.\d+", MUJOCO_INSTALL_HINT), "the hint names no version"
    assert "rl-challenges[mujoco]" in MUJOCO_INSTALL_HINT
    assert "requirements-lock.txt" in MUJOCO_INSTALL_HINT
    assert "./setup.sh" in MUJOCO_INSTALL_HINT


class _MujocoPlain(BaseEnvWrapper):
    """A wrapper on one of Gymnasium's MuJoCo environments that overrides nothing else."""

    def __init__(self, env_name):
        super().__init__(env_name, None, 5, 0, 0.0)
        self._make_env()


@pytest.mark.parametrize("env_name", ["InvertedPendulum-v5", "Hopper-v5"])
def test_without_mujoco_a_mujoco_environment_names_it_and_this_projects_install(
    monkeypatch, env_name
):
    """Any wrapper on a MuJoCo environment, by its registered entry point, gets this project's
    hint before ``gym.make`` runs, not Gymnasium's own."""
    monkeypatch.setitem(sys.modules, "mujoco", None)
    with pytest.raises(ImportError, match=rf"^{env_name} needs MuJoCo.*rl-challenges\[mujoco\]"):
        _MujocoPlain(env_name)


def test_env_marks_skip_with_the_install_hint_as_the_reason(monkeypatch):
    """The tests' marks come from the same table: one skip, whose reason says how to install."""
    from tests.helpers import env_marks

    assert env_marks("CartPole-v1") == []
    monkeypatch.setitem(sys.modules, "mujoco", None)
    (mark,) = env_marks("InvertedPendulum-v5")
    assert mark.name == "skipif" and mark.args == (True,)
    assert mark.kwargs["reason"] == missing_simulator("InvertedPendulum-v5")
