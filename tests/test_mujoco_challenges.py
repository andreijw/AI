"""Unit tests for the MuJoCo challenges (InvertedPendulum-v5, InvertedDoublePendulum-v5,
Hopper-v5, HalfCheetah-v5 and Reacher-v5) and their factories: each test runs on every challenge its table
lists, so the next MuJoCo challenge adds rows, not tests.

Discovery, selection and config reading need no MuJoCo, so they run everywhere (CI included).
Building an environment needs rl-challenges' mujoco extra (./setup.sh): those tests skip without it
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
from rl_halfcheetah.benchmark import HalfCheetahChallenge
from rl_halfcheetah.environments import HalfCheetahEnv
from rl_halfcheetah.environments import make_env_from_config as make_halfcheetah_env_from_config
from rl_hopper.benchmark import HopperChallenge
from rl_hopper.environments import HopperEnv
from rl_hopper.environments import make_env_from_config as make_hopper_env_from_config
from rl_invertedpendulum.benchmark import (
    InvertedDoublePendulumChallenge,
    InvertedPendulumChallenge,
)
from rl_invertedpendulum.environments import (
    InvertedPendulumEnv,
    make_double_env_from_config,
    make_env_from_config,
)
from rl_reacher.benchmark import ReacherChallenge
from rl_reacher.environments import ReacherEnv
from rl_reacher.environments import make_env_from_config as make_reacher_env_from_config
from tests.helpers import (
    minimal_config,
    needs_simulator,
    needs_torch,
    needs_video,
    run_main,
    torch_sac_agent,
    torch_td3_agent,
)

ENV_ID = "InvertedPendulum-v5"
DOUBLE_ENV_ID = "InvertedDoublePendulum-v5"
HOPPER_ENV_ID = "Hopper-v5"
HALFCHEETAH_ENV_ID = "HalfCheetah-v5"
REACHER_ENV_ID = "Reacher-v5"
# All run in MuJoCo, so all need the same install: one mark for every test that builds one.
needs_mujoco_env = needs_simulator(ENV_ID)
ZERO_FORCE = np.zeros(1, dtype=np.float32)
FULL_FORCE = np.full(1, 3.0, dtype=np.float32)
# A SAC small enough to build, save and play in a test.
SMALL_SAC = {"seed": 0, "hidden_sizes": [8]}

CHALLENGES = {
    "invertedpendulum": (InvertedPendulumChallenge, ENV_ID),
    "inverteddoublependulum": (InvertedDoublePendulumChallenge, DOUBLE_ENV_ID),
    "hopper": (HopperChallenge, HOPPER_ENV_ID),
    "halfcheetah": (HalfCheetahChallenge, HALFCHEETAH_ENV_ID),
    "reacher": (ReacherChallenge, REACHER_ENV_ID),
}
FACTORIES = {
    "invertedpendulum": make_env_from_config,
    "inverteddoublependulum": make_double_env_from_config,
    "hopper": make_hopper_env_from_config,
    "halfcheetah": make_halfcheetah_env_from_config,
    "reacher": make_reacher_env_from_config,
}
# Each challenge's observation size, action size and action bound (Gymnasium 1.4, v5).
SPACES = {
    "invertedpendulum": (4, 1, 3.0),
    "inverteddoublependulum": (9, 1, 1.0),
    "hopper": (11, 3, 1.0),
    "halfcheetah": (17, 6, 1.0),
    "reacher": (10, 2, 1.0),
}
# Each challenge's step limit: Gymnasium's max_episode_steps.
STEP_LIMITS = {
    "invertedpendulum": 1000,
    "inverteddoublependulum": 1000,
    "hopper": 1000,
    "halfcheetah": 1000,
    "reacher": 50,
}
# Each challenge's solve threshold: Gymnasium's reward_threshold (the maintainer's decisions,
# 2026-12-14 and, for Hopper and HalfCheetah, 2026-12-17), but for Reacher's. Its reward charges
# for exploration, which the 100-episode training average includes, so -5 and not Gymnasium's
# -3.75 (the maintainer's decision, 2026-12-20).
THRESHOLDS = {
    "invertedpendulum": 950.0,
    "inverteddoublependulum": 9100.0,
    "hopper": 3800.0,
    "halfcheetah": 4800.0,
    "reacher": -5.0,
}
# Each challenge's episode count when no budget is given: HalfCheetah's 1e6 steps are exactly
# 1000 episodes of 1000 steps and Reacher's 150,000 exactly 3000 of 50 (the step budget overrides
# it in every committed config).
DEFAULT_EPISODES = {
    "invertedpendulum": 500,
    "inverteddoublependulum": 500,
    "hopper": 500,
    "halfcheetah": 1000,
    "reacher": 3000,
}


def zero_action(key: str) -> np.ndarray:
    """No force or torque, in the challenge's action shape."""
    return np.zeros(SPACES[key][1], dtype=np.float32)


# ---------------------------------------------------------------------------
# Without MuJoCo: discovery, selection, config reading
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("key", sorted(CHALLENGES))
def test_each_challenge_is_discovered_and_selected_by_its_environment(key):
    challenge_cls, environment_id = CHALLENGES[key]
    threshold = THRESHOLDS[key]
    assert discover_challenges()[key] is challenge_cls
    assert select_challenge(environment_id, None) is challenge_cls
    challenge = challenge_cls()
    assert (challenge.key, challenge.name) == (key, environment_id)
    assert challenge.solve_threshold == threshold
    assert challenge.default_episodes == DEFAULT_EPISODES[key]
    assert challenge.supported_agents == ["random", "sac", "td3"]


@pytest.mark.parametrize("key", sorted(FACTORIES))
@pytest.mark.parametrize(
    "setting",
    [
        {"action_noise_std": 0.1},
        {"action_noise_prob": 0.1},
        {"domain_randomization": {"g": [9, 10]}},
        {"reset_noise_scale": 0.1},
    ],
)
def test_an_unsupported_environment_setting_is_refused_before_anything_is_built(key, setting):
    (name,) = setting
    with pytest.raises(ValueError, match=name):
        FACTORIES[key](setting)


@pytest.mark.parametrize("key", sorted(FACTORIES))
@pytest.mark.parametrize("module", ["mujoco", "imageio"])
def test_without_mujoco_building_the_environment_names_this_projects_install(
    monkeypatch, key, module
):
    """Gymnasium's own hint (pip install "gymnasium[mujoco]") installs outside the lock, and
    without imageio Gymnasium fails inside its renderer with a bare ModuleNotFoundError."""
    environment_id = CHALLENGES[key][1]
    monkeypatch.setitem(sys.modules, module, None)  # importing it now fails, installed or not
    with pytest.raises(
        ImportError,
        match=rf"^{environment_id} needs MuJoCo.*rl-challenges\[mujoco\].*requirements-lock",
    ):
        FACTORIES[key]({"seed": 0})


# ---------------------------------------------------------------------------
# With MuJoCo: the environment
# ---------------------------------------------------------------------------


@needs_mujoco_env
@pytest.mark.parametrize("key", sorted(SPACES))
def test_each_challenge_observes_its_values_and_takes_bounded_actions(key):
    """InvertedPendulum: [x, θ, ẋ, θ̇], force in [-3, 3]. InvertedDoublePendulum: [x, sin θ1,
    sin θ2, cos θ1, cos θ2, ẋ, ω1, ω2, constraint force], force in [-1, 1]. Hopper: [height,
    torso, thigh, leg and foot angles, then the six velocities], three torques in [-1, 1].
    HalfCheetah: [height, pitch, six joint angles, then the nine velocities], six torques in
    [-1, 1]. Reacher: [cos and sin of the two joint angles, the target's x and y, the two joint
    speeds, the fingertip's x and y from the target], two torques in [-1, 1]."""
    observed, acted, bound = SPACES[key]
    env = FACTORIES[key]({"seed": 1})
    try:
        assert env.env_name == CHALLENGES[key][1]
        assert env.observation_space.shape == (observed,)
        assert env.action_space == gym.spaces.Box(-bound, bound, (acted,), np.float32)
        obs, _ = env.reset()
        assert obs.shape == (observed,) and obs.dtype == np.float64 and np.isfinite(obs).all()
        assert env.max_episode_steps == STEP_LIMITS[key], "Gymnasium's limit is the default"
    finally:
        env.close()


@needs_mujoco_env
@pytest.mark.parametrize(
    ("wrapper", "key"),
    [
        (InvertedPendulumEnv, "invertedpendulum"),
        (HopperEnv, "hopper"),
        (HalfCheetahEnv, "halfcheetah"),
        (ReacherEnv, "reacher"),
    ],
)
def test_the_wrapper_built_directly_also_defaults_to_gymnasiums_step_limit(wrapper, key):
    env = wrapper()
    try:
        assert env.env_name == CHALLENGES[key][1]
        assert env.max_episode_steps == STEP_LIMITS[key]
        assert gym.spec(env.env_name).max_episode_steps == STEP_LIMITS[key]
    finally:
        env.close()


@needs_mujoco_env
def test_the_double_pendulum_left_alone_falls_and_terminates_with_no_healthy_reward():
    """With seed 0 and no force the double pendulum falls on the ninth step (Gymnasium 1.4, v5):
    a fall terminates, so the replay buffer stores it without bootstrapping. Every upright step
    earns 10 less the distance and velocity penalties (about 9.35 at the start); v5 gives the
    falling step no healthy reward, only the penalties."""
    env = make_double_env_from_config({"seed": 0})
    try:
        env.reset()
        rewards, terminated, truncated = [], False, False
        while not (terminated or truncated):
            _, reward, terminated, truncated, _ = env.step(ZERO_FORCE)
            rewards.append(reward)
        assert (terminated, truncated) == (True, False), "a fall ends the episode, not the limit"
        assert len(rewards) == 9
        assert all(9.0 < r < 9.36 for r in rewards[:-1]), "10 less small penalties while upright"
        assert rewards[-1] < 0.0, "nothing healthy for the fall, only its penalties"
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
def test_the_hopper_left_alone_tips_over_and_terminates_with_no_healthy_reward():
    """With seed 0 and no torque the hopper's torso tips past 0.2 rad on step 141 (Gymnasium 1.4,
    v5): a fall terminates, so the replay buffer stores it without bootstrapping. Every healthy
    step earns 1 plus its forward speed less the control cost; v5 gives the falling step no
    healthy reward."""
    env = make_hopper_env_from_config({"seed": 0})
    try:
        env.reset()
        survived, terminated, truncated = [], False, False
        while not (terminated or truncated):
            _, _, terminated, truncated, info = env.step(zero_action("hopper"))
            survived.append(info["reward_survive"])
        assert (terminated, truncated) == (True, False), "a fall ends the episode, not the limit"
        assert len(survived) == 141
        assert survived[:-1] == [1.0] * 140, "1 for every healthy step"
        assert survived[-1] == 0.0, "nothing healthy for the fall"
    finally:
        env.close()


# The challenges whose robot moves away from where it starts: their pictures must follow it.
LOCOMOTION = ["halfcheetah", "hopper"]


@needs_mujoco_env
@pytest.mark.parametrize("key", LOCOMOTION)
def test_a_rendered_runner_is_filmed_by_the_camera_that_follows_it(key):
    """Gymnasium 1.4 renders ``rgb_array`` through a free camera that ignores its default
    ``trackbodyid``, so a robot that moves forward leaves the picture within a few hundred steps
    (record.py's videos and the learn page's clip). The model's own ``track`` camera follows the
    robot's centre of mass."""
    import mujoco

    env = FACTORIES[key]({"render_mode": "rgb_array"})
    try:
        unwrapped = env.env.unwrapped
        track = mujoco.mj_name2id(unwrapped.model, mujoco.mjtObj.mjOBJ_CAMERA, "track")
        assert track != -1, "the model defines a camera named track"
        assert unwrapped.mujoco_renderer.camera_id == track
    finally:
        env.close()


@needs_mujoco_env
def test_the_cheetah_never_terminates_even_flipped_and_is_cut_at_1000_steps():
    """HalfCheetah-v5 has no unhealthy state: full bang-bang torques flip it, and it still runs to
    the 1000-step limit, cut there as a truncation. Every step earns its forward speed less 0.1
    times the squared torques, so a step can be negative."""
    env = make_halfcheetah_env_from_config({"seed": 0})
    try:
        env.reset()
        rewards, flags, pitches, step = [], [], [], 0
        terminated = truncated = False
        while not (terminated or truncated):
            torque = np.full(6, 1.0 if (step // 10) % 2 == 0 else -1.0, dtype=np.float32)
            obs, reward, terminated, truncated, info = env.step(torque)
            pitches.append(abs(obs[1]))
            assert reward == pytest.approx(info["reward_forward"] + info["reward_ctrl"])
            rewards.append(reward)
            flags.append((terminated, truncated))
            step += 1
        assert len(rewards) == 1000
        assert max(pitches) > np.pi / 2, "the torques should flip the cheetah past upright"
        assert flags[-1] == (False, True), "the limit cuts the episode; nothing terminates it"
        assert not any(any(flag) for flag in flags[:-1])
        assert min(rewards) < 0.0, "a step backwards, or the control cost, gives a negative reward"
    finally:
        env.close()


@needs_mujoco_env
def test_the_reacher_pays_for_distance_and_torque_and_is_cut_at_50_steps():
    """Reacher-v5 never terminates: every episode is 50 steps, cut as a truncation. Each step costs
    the fingertip's distance to the target, read after the step, and the squared torques, so no
    step earns anything and 0 cannot be reached. Positions are the ones the step left behind:
    recomputing the kinematics first would move them (MuJoCo's body positions lag qpos)."""
    env = make_reacher_env_from_config({"seed": 0})
    try:
        env.reset()
        simulator = env.env.unwrapped
        torques = np.random.default_rng(0).uniform(-1.0, 1.0, size=(STEP_LIMITS["reacher"], 2))
        flags = []
        for torque in torques.astype(np.float32):
            _, reward, terminated, truncated, info = env.step(torque)
            offset = simulator.get_body_com("fingertip") - simulator.get_body_com("target")
            distance, effort = np.linalg.norm(offset), np.square(torque).sum()
            assert info["reward_dist"] == pytest.approx(-distance, abs=1e-6)
            assert info["reward_ctrl"] == pytest.approx(-effort, abs=1e-6)
            assert reward == pytest.approx(-distance - effort, abs=1e-6)
            assert reward < 0.0
            flags.append((terminated, truncated))
        assert flags[-1] == (False, True), "the limit cuts the episode; nothing terminates it"
        assert not any(any(flag) for flag in flags[:-1])
    finally:
        env.close()


@needs_mujoco_env
def test_the_reachers_target_moves_between_episodes_and_stays_put_within_one():
    """Entries 4 and 5 are the target's x and y: drawn within 0.2 of the arm's base at every reset,
    so the agent must learn to reach any point and not one, and fixed until the next."""
    env = make_reacher_env_from_config({"seed": 0})
    push = np.ones(2, dtype=np.float32)
    try:
        targets = []
        for _ in range(20):
            target = env.reset()[0][4:6]
            np.testing.assert_array_equal(env.step(push)[0][4:6], target)
            targets.append(target)
        assert len({tuple(target) for target in targets}) == 20, "a new target every episode"
        assert np.linalg.norm(targets, axis=1).max() < 0.2
    finally:
        env.close()


@needs_mujoco_env
@pytest.mark.parametrize("key", sorted(FACTORIES))
def test_the_step_limit_truncates_the_episode(key):
    """Left alone, the pendulums and the hopper all stay up for the first five steps, and the
    cheetah and the reacher never terminate."""
    env = FACTORIES[key]({"seed": 3, "max_episode_steps": 5})
    try:
        env.reset()
        flags = [env.step(zero_action(key))[2:4] for _ in range(5)]
        assert flags[-1] == (False, True), "the fifth step is cut at the limit"
        assert not any(any(flag) for flag in flags[:-1])
    finally:
        env.close()


@needs_mujoco_env
@pytest.mark.parametrize("key", sorted(FACTORIES))
def test_the_same_seed_gives_the_same_start_and_another_seed_another(key):
    first, again, other = (FACTORIES[key]({"seed": s}) for s in (5, 5, 6))
    try:
        start = first.reset()[0]
        np.testing.assert_array_equal(start, again.reset()[0])
        assert not np.array_equal(start, other.reset()[0]), "another seed, another start"
    finally:
        for env in (first, again, other):
            env.close()


@needs_mujoco_env
@pytest.mark.parametrize("key", sorted(FACTORIES))
def test_observation_noise_is_applied(key):
    """Noise on top of the same start state: every value moves, by much less than a different
    start would (std 0.1, so beyond 1 is a ten-sigma draw). The double pendulum's constraint
    force, always 0 in v5, carries noise too."""
    clean = FACTORIES[key]({"seed": 4})
    noisy = FACTORIES[key]({"seed": 4, "obs_noise_std": 0.1})
    try:
        difference = np.abs(noisy.reset()[0] - clean.reset()[0])
        assert (difference > 0.0).all(), "every observed value should carry noise"
        assert (difference < 1.0).all(), "the noise should sit on the same seeded state"
    finally:
        clean.close()
        noisy.close()


@needs_mujoco_env
@pytest.mark.parametrize(
    ("key", "speeds", "floor"),
    [
        ("invertedpendulum", [2, 3], 0.1),
        ("inverteddoublependulum", [5, 6, 7], 0.1),
        ("hopper", [5, 6, 7, 8, 9, 10], 0.01),
        ("halfcheetah", [8, 9, 10, 11, 12, 13, 14, 15, 16], 0.1),
        ("reacher", [6, 7], 0.1),
    ],
)
def test_mask_velocity_hides_the_speeds_only(key, speeds, floor):
    """InvertedPendulum [x, θ, ẋ, θ̇]: the speeds are entries 2 and 3. InvertedDoublePendulum
    [x, sin θ1, sin θ2, cos θ1, cos θ2, ẋ, ω1, ω2, constraint force]: 5, 6 and 7. Hopper [height,
    4 angles, ẋ, ż, 4 angular speeds]: 5 to 10. HalfCheetah [height, pitch, 6 joint angles,
    ẋ, ż, pitch rate, 6 joint speeds]: 8 to 16. Reacher [cos q1, cos q2, sin q1, sin q2, target
    x, y, 2 joint speeds, fingertip from target x, y]: 6 and 7. After a push they are away from
    zero: the pendulums', the cheetah's and the reacher's beyond 0.1 (the cheetah's slowest at
    about 1.0), the hopper's beyond 0.01 (its slowest, the leg's angular speed, at about 0.03)."""
    clean = FACTORIES[key]({"seed": 2})
    masked = FACTORIES[key]({"seed": 2, "mask_velocity": True})
    try:
        clean.reset()
        masked.reset()
        push = np.asarray(clean.action_space.high)
        seen = clean.step(push)[0]
        hidden = masked.step(push)[0]
        kept = [i for i in range(seen.shape[0]) if i not in speeds]
        np.testing.assert_array_equal(hidden[speeds], np.zeros(len(speeds)))
        np.testing.assert_array_equal(hidden[kept], seen[kept])
        assert (np.abs(seen[speeds]) > floor).all(), "the pushed body is moving"
    finally:
        clean.close()
        masked.close()


# ---------------------------------------------------------------------------
# With MuJoCo: the challenges' agents and the scripts
# ---------------------------------------------------------------------------


@needs_mujoco_env
@pytest.mark.parametrize(
    ("key", "agent_type", "expected_class", "budget"),
    [
        ("invertedpendulum", "random", lambda: ContinuousRandomAgent, 50_000),
        ("invertedpendulum", "sac", lambda: SACAgent, 150_000),
        ("invertedpendulum", "td3", lambda: TD3Agent, 150_000),
        ("inverteddoublependulum", "random", lambda: ContinuousRandomAgent, 50_000),
        ("inverteddoublependulum", "sac", lambda: SACAgent, 300_000),
        ("inverteddoublependulum", "td3", lambda: TD3Agent, 300_000),
        ("hopper", "random", lambda: ContinuousRandomAgent, 50_000),
        # Hopper trains on the PyTorch backend (the maintainer's decision, 2026-12-17).
        pytest.param("hopper", "sac", torch_sac_agent, 1_000_000, marks=needs_torch),
        pytest.param("hopper", "td3", torch_td3_agent, 1_000_000, marks=needs_torch),
        # HalfCheetah's random baseline covers one 100-episode window (the maintainer's decision,
        # 2026-12-17); SAC and TD3 train on the PyTorch backend, as Hopper's.
        ("halfcheetah", "random", lambda: ContinuousRandomAgent, 100_000),
        pytest.param("halfcheetah", "sac", torch_sac_agent, 1_000_000, marks=needs_torch),
        pytest.param("halfcheetah", "td3", torch_td3_agent, 1_000_000, marks=needs_torch),
        # Reacher's random baseline is one 100-episode window; SAC and TD3 train in NumPy.
        ("reacher", "random", lambda: ContinuousRandomAgent, 5_000),
        ("reacher", "sac", lambda: SACAgent, 150_000),
        ("reacher", "td3", lambda: TD3Agent, 150_000),
    ],
)
def test_setup_run_builds_each_agent_from_its_committed_config(
    key, agent_type, expected_class, budget
):
    challenge_cls, environment_id = CHALLENGES[key]
    observed, acted, _ = SPACES[key]
    env, agent, training = challenge_cls().setup_run(agent_type, 1, episodes=None)
    try:
        assert env.env_name == environment_id
        assert type(agent) is expected_class(), f"{agent_type} should build its committed class"
        assert (agent.observation_dim, agent.action_dim) == (observed, acted)
        assert training["total_steps"] == budget
        assert training["max_steps_per_episode"] == STEP_LIMITS[key], "not the trainer's 500"
        assert env.max_episode_steps == STEP_LIMITS[key]
        action = agent.select_action(env.reset()[0], training=True)
        assert env.action_space.contains(np.asarray(action, dtype=env.action_space.dtype))
    finally:
        env.close()


@needs_mujoco_env
@pytest.mark.parametrize("key", sorted(SPACES))
def test_the_agent_gets_the_environments_bounds_without_changing_the_callers_dict(key):
    """InvertedPendulum's force is bounded by ±3, not the agents' default ±1: an agent that kept
    its default could push with a third of the force the task allows. The others'
    are ±1, read from their environments all the same: checked on agent_config's
    output too, since ±1 equals every agent's default and the built agent could not show a
    challenge that drops them."""
    _, acted, bound = SPACES[key]
    challenge = CHALLENGES[key][0]()
    env = challenge.make_env({"seed": 0}, render_mode=None)
    agent_config = dict(SMALL_SAC)
    try:
        built = challenge.agent_config(agent_config, env)
        agent = challenge.make_agent("sac", agent_config, env)
    finally:
        env.close()
    np.testing.assert_allclose(built["action_low"], [-bound] * acted)
    np.testing.assert_allclose(built["action_high"], [bound] * acted)
    np.testing.assert_allclose(agent.action_low, [-bound] * acted)
    np.testing.assert_allclose(agent.action_high, [bound] * acted)
    assert agent_config == SMALL_SAC, "make_agent must not write the bounds into the caller's dict"


@needs_mujoco_env
@needs_video
@pytest.mark.usefixtures("mujoco_gl")
@pytest.mark.parametrize("key", sorted(SPACES))
def test_record_renders_an_episode_to_video(tmp_path, monkeypatch, key):
    """rgb_array rendering goes through MuJoCo's offscreen GL context (EGL here); a SAC checkpoint
    loads and plays its deterministic action."""
    observed, acted, _ = SPACES[key]
    checkpoint = str(tmp_path / "agent.pt")
    SACAgent(observation_dim=observed, action_dim=acted, config=dict(SMALL_SAC)).save(checkpoint)
    config = minimal_config(
        tmp_path,
        environment={"name": CHALLENGES[key][1], "max_episode_steps": 30},
        agent={"type": "sac", "config": dict(SMALL_SAC)},
    )
    video_dir = tmp_path / "videos"
    run_main(
        ["--config", config, "--agent-type", "sac", "--checkpoint", checkpoint]
        + ["--episodes", "1", "--video-dir", str(video_dir)],
        monkeypatch,
        module="record",
    )
    assert os.listdir(video_dir) == [f"{key}-playback-full.mp4"]


@needs_mujoco_env
@pytest.mark.parametrize("key", sorted(THRESHOLDS))
def test_the_benchmark_runs_the_random_agent_and_reports_the_threshold(tmp_path, key):
    threshold = f"{THRESHOLDS[key]:g}"
    report = tmp_path / "report.md"
    result = run_benchmark(
        challenge_name=key,
        settings=BenchmarkSettings(
            agents=("random",), seeds=(1,), episodes=2, eval_episodes=1, output_dir=str(tmp_path)
        ),
        report_path=str(report),
        save_plot=False,
    )
    assert result["challenge"] == CHALLENGES[key][1]
    assert result["summary"]["random"]["runs"] == 1
    assert f"average reward >= {threshold}" in report.read_text(encoding="utf-8")
