"""rl_navigation.planning_comparison's SLAM rows: SlamController, which drives the robot-side loop
(rl_navigation.autonomy.SlamNavigator) on the observation's scan and executed command alone; the
controller table behind PlannerRow; play()'s halt and pose error; and the records' new fields.

Every layout here is a tuning seed (10000 to 10199); 70000 to 70499 are the SLAM rows' judged
layouts and are played once, by the judged run only.
"""

import dataclasses
import json
import math

import gymnasium as gym
import numpy as np
import pytest

from rl_navigation.autonomy import START_COVARIANCE
from rl_navigation.gym_env import DISCRETE_ACTIONS, NavigationGymEnv
from rl_navigation.planning import Command, continuous_action
from rl_navigation.planning_comparison import (
    PLANNER_ROWS,
    SENSOR_PRESETS,
    EpisodeRecord,
    PlannerController,
    PolicyController,
    Row,
    SlamController,
    gate_verdicts,
    load_records,
    play,
    save_records,
)
from rl_navigation.planning_comparison.slam_controller import (
    ENCODER_STREAM,
    START_STREAM,
    StartFrame,
)
from rl_navigation.sim import WheelOdometry
from rl_navigation.sim.kinematics import wrap_angle
from tests.helpers import RecordingController

SEED = 10000  # a tuning layout
LIDAR = SENSOR_PRESETS["lidar360"].env
STEPS = 25  # enough acts for the loop to map, match and drive


def _env(continuous=True, **settings):
    return NavigationGymEnv(continuous=continuous, **{**LIDAR, **settings})


def _recorded(continuous, seed=SEED):
    recording = RecordingController(SlamController())
    env = _env(continuous)
    try:
        play(env, recording, seed, max_steps=STEPS)
    finally:
        env.close()
    return recording


class Untouchable:
    """Stands in for the simulator's state: any read fails the test."""

    def __getattr__(self, name):
        raise AssertionError(f"the controller read the simulator's {name}")


class Mission:
    """A layout that gives only the mission, the start and the goal: the arena (the truth) is
    out of reach at reset too."""

    def __init__(self, layout):
        self.start, self.goal = layout.start.copy(), layout.goal.copy()

    def __getattr__(self, name):
        raise AssertionError(f"the controller read the layout's {name}")


def _read_fails(self, name):
    raise AssertionError(f"the controller read {type(self).__mro__[1].__name__}.{name}")


def _poison(things):
    """Make every attribute read of ``things`` fail, through every reference to them (a copy kept
    at reset included); returns their classes, to undo it. Each gets a subclass that adds no
    slot, so its layout is its class's."""
    classes = [type(thing) for thing in things]
    for thing, cls in zip(things, classes, strict=True):
        poisoned = type(
            f"Poisoned{cls.__name__}", (cls,), {"__slots__": (), "__getattribute__": _read_fails}
        )
        object.__setattr__(thing, "__class__", poisoned)
    return classes


def _blind_actions(observations, continuous, seed=SEED):
    """The actions of a fresh controller reset on ``seed``'s layout seen as its mission only (no
    arena), then given ``observations`` while the environment, its world, layout, arena and
    sensor fail on any read (the layout holds only the mission and the arena), through any reference the controller may have kept."""
    controller = SlamController()
    env = _env(continuous)
    try:
        env.reset(seed=seed)
        layout, env.layout = env.layout, Mission(env.layout)
        controller.reset(env, seed=seed)
        env.layout = layout
        truth = [
            env.world,
            layout.arena,
            env.sensor,
            env,
        ]  # Layout is a tuple: its arena stands for it
        classes = _poison(truth)
        try:
            return [controller.act(obs) for obs in observations]
        finally:
            for thing, cls in zip(truth, classes, strict=True):
                object.__setattr__(thing, "__class__", cls)
    finally:
        env.close()


def _same_actions(first, second):
    return all(np.array_equal(a, b) for a, b in zip(first, second, strict=True))


# ---------------------------------------------------------------------------
# the controller table
# ---------------------------------------------------------------------------


def test_the_slam_rows_play_the_robots_lidar_in_their_own_family():
    assert {name: tuple(row) for name, row in PLANNER_ROWS.items() if row.family == "S"} == {
        "S-slam-c": ("slam", "continuous", "lidar360", "S", "true"),
        "S-slam-d": ("slam", "discrete", "lidar360", "S", "true"),
        "S-slam-c-noisy": ("slam", "continuous", "lidar360", "S", "noisy"),
    }
    assert [n for n, r in PLANNER_ROWS.items() if not r.gated] == ["S-slam-c-noisy"], (
        "the noisy start is reported only"
    )


@pytest.mark.parametrize("name", list(PLANNER_ROWS))
def test_each_planner_row_makes_the_controller_its_map_source_names(name):
    row = PLANNER_ROWS[name]
    controller = row.make_controller()
    if row.map_source == "slam":
        assert type(controller) is SlamController
        assert controller.noisy_start is (row.start == "noisy")
    else:
        assert type(controller) is PlannerController
        assert controller.map_source == row.map_source
    assert controller.sensor == row.sensor
    assert row.make_controller() is not controller, "a new controller for each row played"


# ---------------------------------------------------------------------------
# SlamController
# ---------------------------------------------------------------------------


def test_the_controller_refuses_a_sensor_slam_cannot_match():
    with pytest.raises(ValueError, match="lidar"):
        SlamController(sensor="hc_sr04")
    with pytest.raises(ValueError, match="sensor"):
        SlamController(sensor="sonar")


def test_the_controller_refuses_an_environment_whose_lidar_is_not_the_robots():
    env = NavigationGymEnv(sensor="lidar", lidar_beams=64)
    try:
        env.reset(seed=SEED)
        with pytest.raises(ValueError, match="lidar360"):
            SlamController().reset(env, seed=SEED)
    finally:
        env.close()


def test_the_controller_needs_the_episodes_seed_for_its_encoder_stream():
    env = _env()
    try:
        env.reset(seed=SEED)
        with pytest.raises(ValueError, match="seed"):
            SlamController().reset(env, seed=None)
    finally:
        env.close()


@pytest.mark.parametrize("continuous", [True, False], ids=["c", "d"])
def test_the_controller_never_reads_the_simulators_state_after_reset(continuous):
    """The blind test: with the world, layout and sensor out of reach, the observations of a
    played episode give its actions bit for bit."""
    recording = _recorded(continuous)
    assert len(recording.actions) == STEPS
    assert _same_actions(_blind_actions(recording.observations, continuous), recording.actions)


@pytest.mark.parametrize("continuous", [True, False], ids=["c", "d"])
def test_the_goal_slots_which_come_from_the_true_pose_are_never_read(continuous):
    recording = _recorded(continuous)
    rng = np.random.default_rng(0)
    scrambled = [np.array(obs, copy=True) for obs in recording.observations]
    for obs in scrambled:
        obs[:3] = rng.uniform(-1.0, 1.0, 3)
    assert _same_actions(_blind_actions(scrambled, continuous), recording.actions)


def test_the_encoders_read_the_executed_command_with_noise_from_the_seeds_own_stream(
    monkeypatch,
):
    env = _env()
    try:
        obs, _ = env.reset(seed=SEED)
        controller = SlamController()
        controller.reset(env, seed=SEED)
        loop = controller.slam_navigator
        travels = []
        step = loop.step
        monkeypatch.setattr(loop, "step", lambda t, r: travels.append(np.copy(t)) or step(t, r))
        commands = [(0.6, -0.25), (1.0, 0.5), (0.0, 1.0)]
        for a, b in commands:
            obs = np.array(obs, copy=True)
            obs[3], obs[4] = a, b
            controller.act(obs)
        v_max, omega_max, dt = env.v_max, env.omega_max, env.dt
    finally:
        env.close()
    rng = np.random.default_rng(np.random.SeedSequence([SEED, ENCODER_STREAM]))
    expected = [
        WheelOdometry().read(
            float(np.float32(a)) * v_max, float(np.float32(b)) * omega_max, dt, rng
        )
        for a, b in commands
    ]
    np.testing.assert_allclose(travels, expected, rtol=0, atol=1e-12)


def _travels(seed, monkeypatch):
    env = _env()
    try:
        obs, _ = env.reset(seed=SEED)
        controller = SlamController()
        controller.reset(env, seed=seed)
        loop, travels = controller.slam_navigator, []
        step = loop.step
        monkeypatch.setattr(loop, "step", lambda t, r: travels.append(np.copy(t)) or step(t, r))
        obs = np.array(obs, copy=True)
        obs[3] = 1.0
        controller.act(obs)
        controller.act(obs)
    finally:
        env.close()
    return np.array(travels)


def test_a_seed_gives_the_same_encoder_draws_and_another_seed_others(monkeypatch):
    first = _travels(SEED, monkeypatch)
    np.testing.assert_array_equal(_travels(SEED, monkeypatch), first)
    assert not np.array_equal(_travels(SEED + 1, monkeypatch), first)


def _given_start(layout, seed=SEED):
    """S-slam-c-noisy's start: the true start plus SLAM-4's start error from the seed's stream."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, START_STREAM]))
    given = layout.start + np.sqrt(np.diag(START_COVARIANCE)) * rng.standard_normal(3)
    given[2] = wrap_angle(given[2])
    return given


def _to_given_frame(points, layout, given):
    """World points in the frame SLAM was given: ``s' + R(dtheta) (p - s)``."""
    turn = given[2] - layout.start[2]
    rotation = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])
    return given[:2] + (np.atleast_2d(points) - layout.start[:2]) @ rotation.T


@pytest.mark.parametrize("noisy", [False, True], ids=["true start", "noisy start"])
def test_slam_starts_at_the_layouts_start_or_at_slam_4s_start_error(noisy):
    env = _env()
    try:
        env.reset(seed=SEED)
        controller = SlamController(noisy_start=noisy)
        controller.reset(env, seed=SEED)
        layout = env.layout
    finally:
        env.close()
    loop = controller.slam_navigator
    given = _given_start(layout) if noisy else layout.start
    np.testing.assert_array_equal(loop.pose, given)
    np.testing.assert_array_equal(loop.covariance, START_COVARIANCE)
    if noisy:
        assert not np.allclose(given, layout.start)
        np.testing.assert_allclose(controller.estimated_pose, layout.start, rtol=0, atol=1e-12)
    else:
        np.testing.assert_array_equal(controller.estimated_pose, loop.pose)


def test_the_true_start_loop_takes_the_goal_and_the_arena_as_they_are():
    env = _env()
    try:
        env.reset(seed=SEED)
        controller = SlamController()
        controller.reset(env, seed=SEED)
        goal, (width, height) = env.layout.goal, (env.layout_params.width, env.layout_params.height)
    finally:
        env.close()
    loop = controller.slam_navigator
    np.testing.assert_array_equal(loop.navigator.goal, goal)
    assert loop.world_map.origin == (0.0, 0.0)
    assert loop.world_map.grid(0.1).blocked.shape == (round(height / 0.05), round(width / 0.05))


def test_a_noisy_start_gets_the_goal_and_the_arena_in_the_frame_slam_was_given():
    """goal_map = s' + R(dtheta) (goal - s); the planning window is the smallest box of whole
    SLAM cells holding the arena's four corners in that frame."""
    env = _env()
    try:
        env.reset(seed=SEED)
        controller = SlamController(noisy_start=True)
        controller.reset(env, seed=SEED)
        layout = env.layout
        width, height = env.layout_params.width, env.layout_params.height
    finally:
        env.close()
    given = _given_start(layout)
    loop = controller.slam_navigator
    np.testing.assert_allclose(
        loop.navigator.goal, _to_given_frame(layout.goal, layout, given)[0], rtol=0, atol=1e-12
    )
    corners = _to_given_frame([[0, 0], [width, 0], [0, height], [width, height]], layout, given)
    low = np.floor(corners.min(axis=0) / 0.05 + 1e-9) * 0.05
    high = np.ceil(corners.max(axis=0) / 0.05 - 1e-9) * 0.05
    np.testing.assert_allclose(loop.world_map.origin, low, rtol=0, atol=1e-9)
    rows, cols = loop.world_map.grid(0.1).blocked.shape
    np.testing.assert_allclose((cols, rows), np.round((high - low) / 0.05), rtol=0, atol=0)


def test_the_start_frame_carries_the_start_onto_the_given_pose_and_brings_poses_back():
    start, given = np.array([1.0, 2.0, 0.3]), np.array([1.04, 1.97, 0.35])
    frame = StartFrame(start, given)
    np.testing.assert_allclose(frame.to_given(start[:2])[0], given[:2], atol=1e-12)
    pose = np.array([3.0, 0.5, -2.0])  # far from the start: the rotation matters
    turn = given[2] - start[2]
    rotation = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])
    in_given = np.array([*(given[:2] + rotation @ (pose[:2] - start[:2])), pose[2] + turn])
    np.testing.assert_allclose(frame.to_given(pose[:2])[0], in_given[:2], atol=1e-12)
    np.testing.assert_allclose(frame.pose_to_world(in_given), pose, atol=1e-12)


def test_a_noisy_start_is_scored_after_removing_the_known_start_transform():
    """At the first act the scan is mapped at the given start and SLAM has not moved: no error,
    once the start transform is removed (it would be the start error itself otherwise)."""
    env = _env()
    try:
        record = play(env, SlamController(noisy_start=True), SEED, max_steps=STEPS)
    finally:
        env.close()
    assert record.position_error[0] == pytest.approx(0.0, abs=1e-9)
    assert record.heading_error[0] == pytest.approx(0.0, abs=1e-9)
    assert max(record.position_error) < 0.1


@pytest.mark.parametrize("continuous", [True, False], ids=["c", "d"])
def test_with_no_usable_scan_the_robot_stays_put_then_halts_and_the_episode_stops(continuous):
    """Every reading dropped: never ready, so the zero command (no motion; a spin on the spot for
    the discrete actions, which have no stop row), and lost after SlamNavigatorParams.lost_after
    acts, when play() stops stepping."""
    recording = RecordingController(SlamController())
    env = _env(continuous, dropout_prob=1.0)
    try:
        record = play(env, recording, SEED)
    finally:
        env.close()
    after = recording.inner.slam_navigator.params.lost_after
    if continuous:
        stop = continuous_action(Command(0.0, 0.0), env.v_max, env.omega_max)
        assert _same_actions(recording.actions, [stop] * after)
    else:
        spin = next(i for i, (v, _) in enumerate(DISCRETE_ACTIONS) if v == 0)
        assert recording.actions == [spin] * after
    assert record.halted and not (record.success or record.collision or record.timeout)
    assert (record.steps, len(record.step_ms), len(record.position_error)) == (
        after - 1,
        after,
        after,
    ), "the halting act is timed and scored, then nothing is stepped"
    assert record.path_length == 0.0


def test_the_slam_row_reaches_the_goal_on_tuning_layouts():
    """S-slam-c on its own estimate (about a second per layout)."""
    env = _env()
    try:
        records = [play(env, PLANNER_ROWS["S-slam-c"].make_controller(), s) for s in (10000, 10001)]
    finally:
        env.close()
    for record in records:
        assert record.success and not record.halted
        assert len(record.position_error) == len(record.step_ms) == record.steps
        assert max(record.position_error) < 0.1


# ---------------------------------------------------------------------------
# play(): halt, pose error, seed
# ---------------------------------------------------------------------------


class Scripted:
    """Drives straight on; halts at act ``halt_at``; estimates the true pose plus ``offset``."""

    def __init__(self, halt_at=None, offset=None):
        self.halt_at, self.offset = halt_at, offset
        self.acts, self.seeds = 0, []

    def reset(self, env, *, seed=None):
        self.env, self.acts = env, 0
        self.seeds.append(seed)

    def act(self, observation):
        self.acts += 1
        return np.array([0.0, 0.0], dtype=np.float32)

    @property
    def halted(self):
        return self.halt_at is not None and self.acts > self.halt_at

    @property
    def estimated_pose(self):
        return None if self.offset is None else self.env.world.pose + self.offset

    ladder_level = None


class Counting(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self.steps = 0

    def step(self, action):
        self.steps += 1
        return super().step(action)


@pytest.mark.parametrize("halt_at", [0, 3])
def test_a_halt_ends_the_episode_without_another_step(halt_at):
    env = Counting(NavigationGymEnv())
    try:
        record = play(env, Scripted(halt_at=halt_at), SEED)
    finally:
        env.close()
    assert env.steps == record.steps == halt_at
    assert record.halted and not (record.success or record.collision or record.timeout)
    assert len(record.step_ms) == halt_at + 1
    assert record.time == pytest.approx(0.1 * halt_at)


def test_play_scores_the_estimate_after_each_act_against_the_pose_the_scan_was_taken_at():
    controller = Scripted(halt_at=4, offset=np.array([0.03, -0.04, 0.1]))
    env = NavigationGymEnv()
    try:
        record = play(env, controller, SEED)
    finally:
        env.close()
    assert record.position_error == pytest.approx((0.05,) * 5)
    assert record.heading_error == pytest.approx((0.1,) * 5)
    assert isinstance(record.position_error, tuple) and isinstance(record.heading_error, tuple)


def test_the_heading_error_is_the_wrapped_angle_between_estimate_and_truth():
    controller = Scripted(halt_at=0, offset=np.array([0.0, 0.0, 2 * math.pi - 0.2]))
    env = NavigationGymEnv()
    try:
        record = play(env, controller, SEED)
    finally:
        env.close()
    assert record.heading_error == pytest.approx((0.2,))


class Forward:
    def select_action(self, observation, training=False):
        return 0


@pytest.mark.parametrize(
    "controller",
    [PlannerController("true"), PolicyController(Forward())],
    ids=["planner", "policy"],
)
def test_controllers_without_an_estimate_record_no_pose_error(controller):
    env = NavigationGymEnv(continuous=False)
    try:
        record = play(env, controller, SEED, max_steps=5)
    finally:
        env.close()
    assert (record.halted, record.position_error, record.heading_error) == (False, (), ())
    assert (controller.estimated_pose, controller.halted) == (None, False)


def test_play_hands_the_reset_seed_to_the_controller():
    controller = Scripted(halt_at=0)
    env = NavigationGymEnv()
    try:
        play(env, controller, SEED)
        play(env, controller, SEED + 1)
    finally:
        env.close()
    assert controller.seeds == [SEED, SEED + 1]


# ---------------------------------------------------------------------------
# records
# ---------------------------------------------------------------------------


def _episode(seed=0, **fields):
    values = {
        "seed": seed,
        "success": True,
        "collision": False,
        "timeout": False,
        "steps": 3,
        "reward": 1.0,
        "time": 0.3,
        "path_length": 1.0,
        "shortest_length": 1.0,
        "min_clearance": 0.2,
        "step_ms": (1.0, 2.0, 3.0),
        "ladder_level": 0,
    }
    return EpisodeRecord(**{**values, **fields})


def test_a_record_with_pose_errors_loads_back_equal_with_tuples(tmp_path):
    episodes = (
        _episode(0, halted=True, success=False, position_error=(0.01, 0.02), heading_error=(0.1,)),
        _episode(1),
    )
    row = Row("S-slam-c", "planner", "continuous", None, None, episodes, 0.1)
    save_records(tmp_path / "r.json", [row], [])
    loaded = load_records(tmp_path / "r.json")[0][0]
    assert loaded == row
    assert isinstance(loaded.episodes[1].position_error, tuple)


def test_records_written_before_the_pose_errors_load_with_their_defaults(tmp_path):
    row = Row("P-true-c", "planner", "continuous", None, None, (_episode(),), 0.1)
    save_records(tmp_path / "r.json", [row], [])
    data = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))
    for key in ("halted", "position_error", "heading_error"):
        del data["rows"][0]["episodes"][0][key]
    (tmp_path / "r.json").write_text(json.dumps(data), encoding="utf-8")
    episode = load_records(tmp_path / "r.json")[0][0].episodes[0]
    assert (episode.halted, episode.position_error, episode.heading_error) == (False, (), ())


def test_a_resumed_l1_still_finds_its_episodes_equal_to_p_true_cs(tmp_path):
    """Loaded error fields are tuples, so episode equality holds across a save and a load."""
    episodes = (_episode(0, position_error=(0.01,)), _episode(1, heading_error=(0.2,)))
    rows = [
        Row(name, "planner", "continuous", None, None, episodes, 0.1)
        for name in ("P-true-c", "L-true-c")
    ]
    save_records(tmp_path / "r.json", rows[:1], [])
    loaded = load_records(tmp_path / "r.json")[0][0]
    verdicts = gate_verdicts({"P-true-c": loaded, "L-true-c": rows[1]})
    (verdict,) = [v for v in verdicts if v.gate.name == "L1"]
    assert verdict.same is True
    assert dataclasses.replace(loaded.episodes[0], step_ms=()) == dataclasses.replace(
        episodes[0], step_ms=()
    )
