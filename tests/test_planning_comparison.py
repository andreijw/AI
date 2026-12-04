"""rl_navigation.planning_comparison: the desk harness that plays planners and policies on the same
seeded layouts (controllers, episodes), its statistics (metrics), its JSON records and its report.

Every layout here is a tuning seed (10000 to 10199); 30000 to 30499 are the planning item's judged
layouts and are played once, by the judged run only.
"""

import dataclasses
import hashlib
import json
import math

import numpy as np
import pytest

from rl_navigation.gym_env import DISCRETE_ACTIONS, NavigationGymEnv
from rl_navigation.mapping import HC_SR04_LOG_ODDS, LIDAR_LOG_ODDS
from rl_navigation.planning import DEFAULT_MAP_RANGE, TUNED_SETTINGS
from rl_navigation.planning_comparison import (
    DIVERGENCE_M,
    G4_SCOPE,
    GATE_SETS,
    GATES,
    PLANNER_ROWS,
    SENSOR_PRESETS,
    EpisodeRecord,
    Gate,
    PlannerController,
    PolicyController,
    Row,
    common_successes,
    gate_verdicts,
    load_records,
    mcnemar,
    merge_records,
    planner_family,
    play,
    render_report,
    save_records,
    shortest_length,
    sliding_means,
    speed_verdict,
    spl,
    summarize,
)
from rl_navigation.planning_comparison import report as report_module
from rl_navigation.sim import ROBOT_LIDAR_BEAMS, Arena, Layout, clearance
from tests.helpers import RecordingController

SEED = 10000  # a tuning layout


def _record(seed, success=True, collision=False, **fields):
    values = {
        "steps": 10,
        "reward": 1.0,
        "time": 1.0,
        "path_length": 1.0,
        "shortest_length": 1.0,
        "min_clearance": 0.2,
        "step_ms": (1.0,),
        "ladder_level": None,
    }
    values.update(fields)
    return EpisodeRecord(
        seed=seed,
        success=success,
        collision=collision,
        timeout=not success and not collision and not values.get("halted", False),
        **values,
    )


def _records(outcomes, first_seed=0, **fields):
    """One record per outcome ("s" success, "c" collision, "t" timeout), seeds counting up."""
    return [
        _record(first_seed + i, success=o == "s", collision=o == "c", **fields)
        for i, o in enumerate(outcomes)
    ]


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------


def test_spl_weights_each_success_by_shortest_over_the_longer_of_the_two():
    records = [
        _record(0, path_length=2.0, shortest_length=1.0),  # 1 / 2
        _record(1, path_length=0.8, shortest_length=1.0),  # stopped inside the goal radius: 1
        _record(2, success=False, path_length=0.5, shortest_length=1.0),  # 0
        _record(3, path_length=4.0, shortest_length=2.0),  # 2 / 4
    ]
    assert spl(records) == pytest.approx((0.5 + 1.0 + 0.0 + 0.5) / 4)


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        # b = 1 first only, c = 6 second only: 2 (C(7,0) + C(7,1)) / 2^7 = 16 / 128.
        ("sssss" + "s" + "tttttt", "sssss" + "t" + "ssssss", (1, 6, 0.125)),
        ("ccccc", "sssss", (0, 5, 0.0625)),  # 2 / 2^5
        ("ssstttc", "tttsssc", (3, 3, 1.0)),  # two-sided, capped at 1
        ("ssss", "ssss", (0, 0, 1.0)),  # no discordant pair
    ],
)
def test_mcnemar_is_the_exact_binomial_test_on_the_discordant_pairs(first, second, expected):
    result = mcnemar(_records(first), _records(second))
    assert (result.first_only, result.second_only) == expected[:2]
    assert result.p_value == pytest.approx(expected[2])


def test_pairings_refuse_rows_played_on_different_layouts():
    with pytest.raises(ValueError, match="same seeds"):
        mcnemar(_records("ss"), _records("ss", first_seed=1))
    with pytest.raises(ValueError, match="same seeds"):
        common_successes(_records("ss"), _records("sss"))


def test_medians_are_taken_on_the_layouts_both_rows_reached():
    first = [
        _record(0, path_length=1.0, time=4.0),
        _record(1, path_length=3.0, time=8.0),
        _record(2, path_length=9.0, time=99.0),  # the second row failed here: left out
        _record(3, success=False, path_length=0.1, time=0.1),
    ]
    second = [
        _record(0, path_length=2.0, time=5.0),
        _record(1, path_length=2.0, time=7.0),
        _record(2, success=False),
        _record(3, path_length=5.0, time=50.0),  # the first row failed here: left out
    ]
    common = common_successes(first, second)
    assert common.count == 2
    assert (common.first_path, common.second_path) == (2.0, 2.0)
    assert (common.first_time, common.second_time) == (6.0, 6.0)


def test_with_no_common_success_the_medians_are_nan():
    common = common_successes(_records("st"), _records("ts"))
    assert common.count == 0 and math.isnan(common.first_path) and math.isnan(common.second_time)


def test_sliding_means_average_every_window_of_one_replan_period():
    np.testing.assert_allclose(sliding_means([1.0, 2.0, 3.0, 4.0, 8.0], 3), [2.0, 3.0, 5.0])
    np.testing.assert_allclose(sliding_means([1.0, 2.0], 3), [1.5]), "shorter: one, of all"


def test_a_summary_counts_outcomes_and_pools_the_step_times():
    records = [
        *_records("sss", min_clearance=0.3, step_ms=(1.0, 2.0, 3.0)),
        _record(3, success=False, collision=True, min_clearance=0.1, step_ms=(9.0,)),
        _record(4, success=False, min_clearance=0.2, ladder_level=1, step_ms=(1.0,)),
    ]
    summary = summarize(records, period=2)
    assert (summary.episodes, summary.successes, summary.collisions, summary.timeouts) == (
        5,
        3,
        1,
        1,
    )
    assert summary.success_rate == pytest.approx(0.6)
    assert summary.min_clearance == pytest.approx(0.1)
    assert summary.reduced_margin == 1, "one episode planned below the full margin"
    assert summary.step_ms_max == 9.0
    # Windows of 2 per episode: (1.5, 2.5) three times, then 9 and 1 (one step each).
    assert summary.sliding_ms_p99 == pytest.approx(np.quantile([1.5, 2.5] * 3 + [9.0, 1.0], 0.99))


def test_the_time_to_goal_is_the_median_over_successes_only():
    records = [
        *_records("ss", time=2.0),
        _record(2, time=5.0),
        _record(3, success=False, time=40.0),  # a timeout's time is not a time to goal
    ]
    assert summarize(records).time_to_goal_median == pytest.approx(2.0)
    assert math.isnan(summarize(_records("tc")).time_to_goal_median), "no success: no time"


def _row(name, outcomes, setting=None, value=None, kind=None, actions=None, radius=0.1, **fields):
    """A row of hand-made records; a planner row's kind and action kind follow its name."""
    kind = kind or ("planner" if name.startswith(("P-", "L-", "S-")) else "policy")
    actions = actions or (
        "discrete" if name.endswith("-d") or name.startswith("DQN") else "continuous"
    )
    return Row(name, kind, actions, setting, value, tuple(_records(outcomes, **fields)), radius)


def _gate_row(name, successes, collisions=0, clearance_value=0.2, n=500, radius=0.1):
    outcomes = "s" * successes + "c" * collisions + "t" * (n - successes - collisions)
    return {name: _row(name, outcomes, radius=radius, min_clearance=clearance_value)}


@pytest.mark.parametrize(
    ("row", "successes", "collisions", "clearance_value", "passed"),
    [
        # G1: success >= 98 % (490 of 500), no collision, clearance >= r + 0.01.
        ("P-true-c", 490, 0, 0.11, True),
        ("P-true-c", 489, 0, 0.2, False),
        ("P-true-c", 499, 1, 0.2, False),
        ("P-true-c", 500, 0, 0.1099, False),
        # G2: success >= 97 % (485), collisions <= 0.5 % (2.5 of 500), clearance >= r + 0.005.
        ("P-true-d", 485, 2, 0.105, True),
        ("P-true-d", 484, 0, 0.2, False),
        ("P-true-d", 497, 3, 0.2, False),
        ("P-true-d", 500, 0, 0.1049, False),
        # G3c and G3d: success >= 93 % (465), collisions <= 2 % (10); no clearance bound.
        ("P-online-c", 465, 10, 0.0, True),
        ("P-online-c", 464, 0, 0.2, False),
        ("P-online-c", 470, 11, 0.2, False),
        ("P-online-d", 465, 10, 0.0, True),
        ("P-online-d", 464, 0, 0.2, False),
        ("P-online-d", 470, 11, 0.2, False),
    ],
)
def test_each_gate_holds_on_its_own_boundaries(row, successes, collisions, clearance_value, passed):
    (verdict,) = gate_verdicts(_gate_row(row, successes, collisions, clearance_value))
    assert verdict.gate.row == row
    assert verdict.passed is passed, (
        f"{verdict.gate.name}: {successes} / {collisions} / {clearance_value}"
    )


def test_the_clearance_gate_uses_the_rows_robot_radius():
    """0.13 m clears r + 0.01 for a 0.1 m robot, not for a 0.15 m one."""
    assert gate_verdicts(_gate_row("P-true-c", 500, clearance_value=0.13))[0].passed
    assert not gate_verdicts(_gate_row("P-true-c", 500, clearance_value=0.13, radius=0.15))[
        0
    ].passed


def test_the_registered_gates_are_the_plans():
    assert [
        (g.name, g.row, g.min_success, g.max_collision_rate, g.min_clearance) for g in GATES
    ] == [
        ("G1", "P-true-c", 0.98, 0.0, 0.01),
        ("G2", "P-true-d", 0.97, 0.005, 0.005),
        ("G3c", "P-online-c", 0.93, 0.02, None),
        ("G3d", "P-online-d", 0.93, 0.02, None),
    ]


def test_the_lidar_gates_are_the_approved_proposals():
    """Registered by the maintainer after the tuning run (2026-12-01): L1 and L2 are G1's and G2's
    bounds on the true map, each with its HC-SR04 row played alike; L3c at least 98.2 % and L3d
    97.6 % of all layouts (at most 9 and 12 failures of 500), no collision; L4 is G4."""
    lidar = GATE_SETS["L"]
    assert [
        (g.name, g.row, g.min_success, g.max_collision_rate, g.min_clearance, g.same_as)
        for g in lidar.gates
    ] == [
        ("L1", "L-true-c", 0.98, 0.0, 0.01, "P-true-c"),
        ("L2", "L-true-d", 0.97, 0.005, 0.005, "P-true-d"),
        ("L3c", "L-online-c", 0.982, 0.0, None, None),
        ("L3d", "L-online-d", 0.976, 0.0, None, None),
    ]
    assert lidar.speed_gate == "L4" and GATE_SETS["P"].speed_gate == "G4"
    assert GATE_SETS["P"].gates == GATES, "the HC-SR04 gates are unchanged"
    assert lidar.time_to_goal and not GATE_SETS["P"].time_to_goal


def _true_pair(lidar_outcomes="ssss", **lidar_fields):
    return {
        "P-true-c": _row("P-true-c", "ssss", min_clearance=0.2),
        "L-true-c": _row("L-true-c", lidar_outcomes, min_clearance=0.2, **lidar_fields),
    }


def test_l1_holds_only_when_the_lidar_true_row_plays_its_hc_sr04_row_episode_by_episode():
    """The true-map planner reads no reading, so the sensor must not change a single episode."""
    by_gate = {v.gate.name: v for v in gate_verdicts(_true_pair())}
    assert by_gate["L1"].passed and by_gate["L1"].same is True
    # Every bound still holds, but one episode took other steps.
    longer = _true_pair()
    lidar = longer["L-true-c"]
    longer["L-true-c"] = dataclasses.replace(
        lidar, episodes=(*lidar.episodes[:3], _record(3, steps=11, min_clearance=0.2))
    )
    verdict = {v.gate.name: v for v in gate_verdicts(longer)}["L1"]
    assert verdict.same is False and not verdict.passed, "an episode differs: L1 fails"
    alone = {"L-true-c": _true_pair()["L-true-c"]}
    verdict = {v.gate.name: v for v in gate_verdicts(alone)}["L1"]
    assert verdict.same is None and not verdict.passed, "without P-true-c L1 cannot hold"


@pytest.mark.parametrize(
    ("row", "successes", "collisions", "passed"),
    [
        # L3c: at most 9 failures of 500 (98.2 %), no collision.
        ("L-online-c", 491, 0, True),
        ("L-online-c", 490, 0, False),
        ("L-online-c", 499, 1, False),
        # L3d: at most 12 failures of 500 (97.6 %), no collision.
        ("L-online-d", 488, 0, True),
        ("L-online-d", 487, 0, False),
        ("L-online-d", 499, 1, False),
    ],
)
def test_each_lidar_online_gate_holds_on_its_own_boundaries(row, successes, collisions, passed):
    (verdict,) = gate_verdicts(_gate_row(row, successes, collisions))
    assert verdict.gate.row == row, "a gate judges only its own family's row"
    assert verdict.passed is passed, f"{verdict.gate.name}: {successes} / {collisions}"


@pytest.mark.parametrize(
    ("step_ms", "passed"),
    [
        ((15.0,) * 10, True),  # sliding p99 exactly 15 ms
        ((15.1,) * 10, False),
        ((1.0,) * 9 + (100.5,), False),  # one step over 100 ms
    ],
)
def test_the_speed_gate_g4_bounds_the_sliding_mean_and_every_step(step_ms, passed):
    assert speed_verdict(summarize([_record(0, step_ms=step_ms)])).passed is passed


# ---------------------------------------------------------------------------
# controllers and episodes, in the navigation environment
# ---------------------------------------------------------------------------


def _replay(actions, seed, continuous):
    """The observations, rewards and positions of a plain run of ``actions`` from ``seed``."""
    env = NavigationGymEnv(continuous=continuous)
    try:
        obs, _ = env.reset(seed=seed)
        observations, rewards, positions = [obs], [], [env.world.pose[:2].copy()]
        for action in actions:
            obs, reward, _, _, _ = env.step(action)
            observations.append(obs)
            rewards.append(reward)
            positions.append(env.world.pose[:2].copy())
        return observations, rewards, np.array(positions), env.layout
    finally:
        env.close()


@pytest.mark.parametrize(
    ("map_source", "continuous", "seed"),
    [("online", True, 10003), ("online", False, 10003), ("true", True, SEED)],
)
def test_an_episode_record_is_what_a_plain_run_of_its_actions_gives(map_source, continuous, seed):
    """The online controller builds its map from the readings in the observation and reads no
    scan of its own: a second read would draw the episode generator's noise and dropout, and a
    plain run of the same actions would then see other observations."""
    controller = RecordingController(PlannerController(map_source))
    env = NavigationGymEnv(continuous=continuous)
    try:
        record = play(env, controller, seed)
    finally:
        env.close()
    observations, rewards, positions, layout = _replay(controller.actions, seed, continuous)
    for i, (seen, plain) in enumerate(zip(controller.observations, observations, strict=False)):
        np.testing.assert_array_equal(
            seen, plain, err_msg=f"observation {i} differs from a plain run"
        )
    assert record.seed == seed and record.steps == len(controller.actions) == len(record.step_ms)
    assert record.reward == pytest.approx(sum(rewards))
    assert record.path_length == pytest.approx(np.hypot(*np.diff(positions, axis=0).T).sum())
    assert record.min_clearance == pytest.approx(clearance(layout.arena, positions).min())
    assert record.time == pytest.approx(0.1 * record.steps)
    assert record.success and not record.collision and not record.timeout, "a tuning layout reached"
    assert record.ladder_level in (0, 1, 2)
    assert record.plan_ms_max == max(record.step_ms)


def test_the_online_planner_is_not_stalled_by_a_false_wall_at_the_map_range_edge():
    """Tuning layout 10116, continuous actions: a near reading wrote a false hit into the cell
    where the 1.0 m map range falls, across the route, and far readings left that cell alone, so
    the robot turned in place until the 400-step limit. With the edge cell cleared it reaches the
    goal (260 steps when the fix was probed)."""
    env = NavigationGymEnv(continuous=True)
    try:
        record = play(env, PlannerController("online"), 10116)
    finally:
        env.close()
    assert record.success, f"10116 should reach the goal, got {record.steps} steps, no success"


def test_shortest_length_is_the_smoothed_plan_at_no_margin_and_at_least_the_straight_line():
    env = NavigationGymEnv()
    try:
        env.reset(seed=SEED)
        layout = env.layout
    finally:
        env.close()
    length = shortest_length(layout, robot_radius=0.1)
    straight = float(np.hypot(*(layout.goal - layout.start[:2])))
    assert straight <= length < 1.5 * straight


def test_play_keeps_the_shortest_length_of_each_seed_in_the_cache_it_is_given(monkeypatch):
    cache = {}
    env = NavigationGymEnv()
    try:
        first = play(env, PlannerController("true"), SEED, shortest_cache=cache, max_steps=2)
        assert cache == {SEED: first.shortest_length}
        cache[SEED] = 123.0
        again = play(env, PlannerController("true"), SEED, shortest_cache=cache, max_steps=2)
    finally:
        env.close()
    assert again.shortest_length == 123.0, "the cached length is used, not recomputed"


def test_an_episode_cut_at_max_steps_is_a_timeout():
    env = NavigationGymEnv()
    try:
        record = play(env, PlannerController("true"), SEED, max_steps=3)
    finally:
        env.close()
    assert record.steps == 3 and record.timeout and not record.success and not record.collision


class Straight:
    def __init__(self):
        self.training = []

    def select_action(self, observation, training=False):
        self.training.append(training)
        return 0  # DISCRETE_ACTIONS[0]: straight ahead at full speed


def test_a_policy_is_played_greedily_until_it_collides():
    policy = Straight()
    env = NavigationGymEnv(continuous=False)
    try:
        record = play(env, PolicyController(policy), SEED)
    finally:
        env.close()
    assert set(policy.training) == {False}, "every action is chosen with training=False"
    assert record.collision and not record.success and not record.timeout
    assert record.ladder_level is None, "a policy has no margin ladder"


@pytest.mark.parametrize("continuous", [True, False])
def test_the_planner_takes_the_tuned_settings_of_the_action_kind(continuous):
    controller = PlannerController("true")
    env = NavigationGymEnv(continuous=continuous)
    try:
        env.reset(seed=SEED)
        controller.reset(env)
        action = controller.act(None)
    finally:
        env.close()
    settings = TUNED_SETTINGS["continuous" if continuous else "discrete"]
    navigator = controller.navigator
    assert navigator.params.margin == settings.margin
    assert navigator.follower_params.turn_in_place == settings.turn_in_place
    assert (navigator.follower_params.v_max, navigator.follower_params.dt) == (env.v_max, env.dt)
    if continuous:
        assert np.shape(action) == (2,)
    else:
        assert action in range(len(DISCRETE_ACTIONS))


def test_the_tuned_settings_are_pr_2s_and_live_on_the_robot_side():
    """rl_navigation.planning holds them, so the robot imports the settings the comparison judged."""
    import rl_navigation.planning as planning

    assert {"TUNED_SETTINGS", "PlannerSettings", "DEFAULT_MAP_RANGE"} <= set(planning.__all__)
    assert DEFAULT_MAP_RANGE == 1.0
    assert TUNED_SETTINGS["continuous"].margin == 0.05
    assert TUNED_SETTINGS["continuous"].turn_in_place == pytest.approx(math.radians(25))
    assert TUNED_SETTINGS["discrete"].margin == 0.06
    assert TUNED_SETTINGS["discrete"].turn_in_place == pytest.approx(math.radians(45))


def test_the_planner_rows_name_their_map_action_kind_sensor_and_family():
    assert {name: tuple(row)[:4] for name, row in PLANNER_ROWS.items() if row.family != "S"} == {
        "P-true-c": ("true", "continuous", "hc_sr04", "P"),
        "P-true-d": ("true", "discrete", "hc_sr04", "P"),
        "P-online-c": ("online", "continuous", "hc_sr04", "P"),
        "P-online-d": ("online", "discrete", "hc_sr04", "P"),
        "L-true-c": ("true", "continuous", "lidar360", "L"),
        "L-true-d": ("true", "discrete", "lidar360", "L"),
        "L-online-c": ("online", "continuous", "lidar360", "L"),
        "L-online-d": ("online", "discrete", "lidar360", "L"),
    }
    assert planner_family("L-online-d") == "L" and planner_family("TD3 s1") is None


def test_the_robot_lidar_has_360_beams_and_the_slam_rows_use_it():
    """The maintainer's choice, 2026-11-09: 360 degrees at 1 degree per beam."""
    from rl_navigation.slam.scan_evaluation import SCAN1_ROWS, SLAM4_ROWS

    assert ROBOT_LIDAR_BEAMS == 360
    assert SENSOR_PRESETS["lidar360"].env == {"sensor": "lidar", "lidar_beams": ROBOT_LIDAR_BEAMS}
    assert SENSOR_PRESETS["hc_sr04"].env == {"sensor": "hc_sr04"}
    for row in (SCAN1_ROWS["a"], SLAM4_ROWS["a"], SLAM4_ROWS["d"], SLAM4_ROWS["big360"]):
        assert row.sensor().num_readings == ROBOT_LIDAR_BEAMS


@pytest.mark.parametrize(
    ("sensor", "model", "readings"),
    [("hc_sr04", HC_SR04_LOG_ODDS, 5), ("lidar360", LIDAR_LOG_ODDS, ROBOT_LIDAR_BEAMS)],
)
def test_the_online_map_takes_the_log_odds_of_the_planners_sensor(sensor, model, readings):
    """One table names both the environment a sensor's rows play and their map's model."""
    preset = SENSOR_PRESETS[sensor]
    assert preset.log_odds == model
    controller = PlannerController("online", sensor=sensor)
    env = NavigationGymEnv(**preset.env)
    try:
        obs, _ = env.reset(seed=SEED)
        controller.reset(env)
        controller.act(obs)
    finally:
        env.close()
    assert np.shape(obs) == (5 + readings,)
    assert controller.world_map.occupancy.model == model
    assert controller.world_map.occupancy.log_odds.any(), "the scan wrote the map"


def test_a_planner_refuses_an_environment_with_another_sensor_than_its_own():
    env = NavigationGymEnv()  # the HC-SR04
    try:
        env.reset(seed=SEED)
        for map_source in ("true", "online"):
            with pytest.raises(ValueError, match="lidar360"):
                PlannerController(map_source, sensor="lidar360").reset(env)
    finally:
        env.close()


def test_a_planner_refuses_an_unknown_sensor():
    with pytest.raises(ValueError, match="sensor"):
        PlannerController("online", sensor="sonar")


@pytest.mark.parametrize("continuous", [True, False])
def test_the_true_map_planner_plays_alike_on_either_sensor(continuous):
    """It reads no reading, so the lidar's L-true rows are the HC-SR04's P-true rows."""
    played = {}
    for sensor in ("hc_sr04", "lidar360"):
        env = NavigationGymEnv(continuous=continuous, **SENSOR_PRESETS[sensor].env)
        try:
            played[sensor] = [
                play(env, PlannerController("true", sensor=sensor), seed)
                for seed in (SEED, SEED + 1, SEED + 2)
            ]
        finally:
            env.close()
    for hc, lidar in zip(played["hc_sr04"], played["lidar360"], strict=True):
        assert (hc.seed, hc.success, hc.steps, hc.path_length, hc.min_clearance) == (
            lidar.seed,
            lidar.success,
            lidar.steps,
            lidar.path_length,
            lidar.min_clearance,
        ), f"layout {hc.seed} plays differently with the lidar"


@pytest.mark.parametrize("continuous", [True, False])
def test_the_lidar_online_planner_reaches_a_tuning_goal(continuous):
    env = NavigationGymEnv(continuous=continuous, **SENSOR_PRESETS["lidar360"].env)
    try:
        record = play(env, PlannerController("online", sensor="lidar360"), 10003)
    finally:
        env.close()
    assert record.success and not record.collision, "tuning layout 10003 reached on the lidar map"


def test_the_ladder_level_is_the_margin_the_plan_needed():
    """A 0.33 m gap centred on a cell row: shut at the continuous margin (0.175 m on each side of
    the centre line), open at half of it (0.15 m)."""
    gap = Arena(5.0, 5.0, boxes=[[2.4, 0.0, 2.6, 2.36], [2.4, 2.69, 2.6, 5.0]])
    controller = PlannerController("true")
    env = NavigationGymEnv()
    try:
        obs, _ = env.reset(
            options={"layout": Layout(gap, np.array([1.0, 2.525, 0.0]), [4.0, 2.525])}
        )
        controller.reset(env)
        assert controller.ladder_level is None, "no plan before the first step"
        controller.act(obs)
    finally:
        env.close()
    assert controller.ladder_level == 1


# A goal walled in by four boxes: no path at any margin.
WALLED_GOAL = Layout(
    Arena(
        5.0,
        5.0,
        boxes=[
            [3.0, 3.0, 4.0, 3.1],
            [3.0, 3.9, 4.0, 4.0],
            [3.0, 3.0, 3.1, 4.0],
            [3.9, 3.0, 4.0, 4.0],
        ],
    ),
    np.array([1.0, 1.0, 0.0]),
    np.array([3.5, 3.5]),
)


def test_with_no_path_ever_found_the_ladder_level_is_none():
    controller = PlannerController("true")
    env = NavigationGymEnv()
    try:
        obs, _ = env.reset(options={"layout": WALLED_GOAL})
        controller.reset(env)
        for _ in range(3):
            obs, *_ = env.step(controller.act(obs))
    finally:
        env.close()
    assert controller.navigator.status == "no_path"
    assert controller.ladder_level is None


def test_with_no_path_the_shortest_length_is_the_straight_line():
    assert shortest_length(WALLED_GOAL, robot_radius=0.1) == pytest.approx(np.hypot(2.5, 2.5))


def test_an_observation_of_dropouts_writes_no_cell_of_the_online_map():
    """A dropout reads the sensor's maximum range (1 in the observation): an unusable reading, so
    it neither marks nor clears a cell and the online map stays unknown."""
    controller = PlannerController("online")
    env = NavigationGymEnv()
    try:
        obs, _ = env.reset(seed=SEED)
        controller.reset(env)
        dropped = np.array(obs)
        dropped[5:] = 1.0
        controller.act(dropped)
    finally:
        env.close()
    assert controller.map_range == DEFAULT_MAP_RANGE
    assert not controller.world_map.occupancy.log_odds.any(), "no cell written"


def test_a_planner_refuses_an_unknown_map_source():
    with pytest.raises(ValueError, match="map_source"):
        PlannerController("lidar")


def test_the_online_planner_refuses_an_observation_that_is_not_the_raw_one():
    controller = PlannerController("online")
    env = NavigationGymEnv()
    try:
        obs, _ = env.reset(seed=SEED)
        controller.reset(env)
        with pytest.raises(ValueError, match="observation"):
            controller.act(np.concatenate([obs, obs]))  # a frame stack, say
    finally:
        env.close()


def test_a_controller_needs_a_navigation_environment():
    with pytest.raises(TypeError, match="NavigationGymEnv"):
        play(object(), PolicyController(Straight()), SEED)


# ---------------------------------------------------------------------------
# records and report
# ---------------------------------------------------------------------------


def _rows():
    return [
        _row("P-true-c", "ssss"),
        _row("P-online-c", "ssst"),
        _row("P-online-c", "sstt", "dropout_prob", 0.4),
        # Two planner rows no policy row matches: another value, and the value on another setting.
        _row("P-online-c", "ssss", "dropout_prob", 0.1),
        _row("P-online-c", "tttt", "sensor_noise_std", 0.4),
        _row("TD3 s1", "sctt"),
        _row("TD3 s1", "ssss", "dropout_prob", 0.4),
    ]


def test_records_round_trip_through_json(tmp_path):
    path = tmp_path / "out" / "records.json"
    header = [("Seeds", "0 to 3"), ("Config", "`a.yaml`")]
    rows = [*_rows(), _row("x", "s", kind="planner", radius=0.125, ladder_level=2)]
    save_records(path, rows, header)
    assert load_records(path) == (rows, header)


def test_loading_refuses_another_format(tmp_path):
    path = tmp_path / "records.json"
    path.write_text(json.dumps({"format": 99, "header": [], "rows": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="format"):
        load_records(path)


def test_merging_joins_the_rows_of_files_played_on_the_same_seeds(tmp_path):
    rows = _rows()
    save_records(tmp_path / "a.json", rows[:2], [("Seeds", "0 to 3"), ("Job", "a")])
    save_records(tmp_path / "b.json", rows[2:], [("Seeds", "0 to 3"), ("Job", "b")])
    merged, header = merge_records([tmp_path / "a.json", tmp_path / "b.json"])
    assert merged == rows
    assert header == [("Seeds", "0 to 3"), ("Job", "a"), ("Job", "b")], "repeated lines once"


def test_merging_refuses_other_seeds_or_a_row_twice(tmp_path):
    rows = _rows()
    save_records(tmp_path / "a.json", rows[:1], [])
    other = _row("P-true-d", "ss", first_seed=7)
    save_records(tmp_path / "b.json", [other], [])
    with pytest.raises(ValueError, match="seeds"):
        merge_records([tmp_path / "a.json", tmp_path / "b.json"])
    with pytest.raises(ValueError, match="twice"):
        merge_records([tmp_path / "a.json", tmp_path / "a.json"])


def test_the_report_states_the_gates_and_pairs_each_policy_with_each_planner():
    report = render_report(_rows(), title="Planning comparison", header=[("Seeds", "0 to 3")])
    assert report.startswith("# Planning comparison\n")
    assert "- **Seeds**: 0 to 3" in report
    # G1 holds on 4 of 4; G3c fails at 3 of 4 (75 % < 93 %); G2 and G3d were not played.
    assert "| G1 | P-true-c | 100.0% (4/4) | 0 (0.0%) | 0.200 | pass |" in report
    assert "| G3c | P-online-c | 75.0% (3/4) | 0 (0.0%) | 0.200 | FAIL |" in report
    assert "| G2 | P-true-d | – | – | – | not played |" in report
    assert "| G3d | P-online-d | – | – | – | not played |" in report
    assert "r = 0.1 m" in report, "the radius is the rows' own"
    # TD3 against P-online-c at dropout 0.4: TD3 only on seeds 2 and 3, McNemar 2 / 2^2 * 2 = 0.5.
    assert "| TD3 s1 | P-online-c | dropout_prob | 0.4 | 2 | 2 | 0 | 0.500 |" in report
    # Nominal: against both planners; never across a perturbation.
    assert "| TD3 s1 | P-true-c | nominal | – | 1 | 0 | 3 | 0.250 |" in report
    assert report.count("| TD3 s1 | P-") == 3
    # Like for like: the continuous policy against the online continuous planner.
    assert report.count("| primary |") == 2
    assert "| TD3 s1 | P-online-c | nominal | – | 1 | 0 | 2 | 0.500 |" in report
    nominal_true = next(line for line in report.splitlines() if "| TD3 s1 | P-true-c |" in line)
    assert nominal_true.endswith("| – |"), "the oracle pairing is not primary"
    # The SPL biases are stated.
    assert "overestimates" in report and "goal radius" in report
    assert "| P-online-c | dropout_prob | 0.4 | 4 | 50.0% (15.0–85.0) |" in report


def test_the_report_gives_the_spread_across_an_agents_checkpoints_and_no_pooled_claim():
    rows = [
        _row("P-online-c", "ssst"),
        _row("TD3 s1", "ssss"),
        _row("TD3 s2", "sstt"),
        _row("DQN s42", "tttt"),
    ]
    report = render_report(rows, title="t", header=[])
    # TD3: 100 % and 50 % against the planner's 75 %, so +25 and -25 points.
    assert "| TD3 | P-online-c | nominal | – | 2 | 50.0 to 100.0% | -25.0 to +25.0 |" in report
    assert "| DQN | P-online-c |" not in report, "one checkpoint has no spread"


def test_a_report_with_one_checkpoint_per_agent_has_no_spread_section():
    assert "Spread" not in render_report(_rows(), title="t", header=[])


def test_a_discrete_policy_is_primary_against_the_online_discrete_planner():
    rows = [_row("P-online-d", "ss"), _row("P-online-c", "ss"), _row("DQN s42", "ss")]
    lines = render_report(rows, title="t", header=[]).splitlines()
    assert next(x for x in lines if x.startswith("| DQN s42 | P-online-d |")).endswith(
        "| primary |"
    )
    assert next(x for x in lines if x.startswith("| DQN s42 | P-online-c |")).endswith("| – |")


def test_g4_judges_the_nominal_planner_rows_by_the_maintainers_decision():
    """The maintainer's decision, 2026-11-15: the four planner rows at nominal sensors only."""
    assert G4_SCOPE == "nominal"


# _rows() has P-true-c and P-online-c nominal (P-true-d and P-online-d not played) and three
# perturbed P-online-c rows.
@pytest.mark.parametrize(("scope", "rows_timed"), [("nominal", 4), ("every", 7)])
def test_the_g4_scope_chooses_the_rows_timed_and_the_wording(monkeypatch, scope, rows_timed):
    monkeypatch.setattr(report_module, "G4_SCOPE", scope)
    report = render_report(_rows(), title="t", header=[])
    g4 = report[report.index("| G4 Row |") :].split("\n\n")[0].splitlines()[2:]
    assert len(g4) == rows_timed
    wording = "each planner's nominal row" if scope == "nominal" else "every planner row"
    assert f"**G4** ({wording})" in report


def test_a_report_needs_one_robot_radius():
    rows = [_row("P-true-c", "s"), _row("P-true-d", "s", radius=0.2)]
    with pytest.raises(ValueError, match="robot radius"):
        render_report(rows, title="t", header=[])


def test_g4_is_judged_from_the_solo_timing_rows_when_given():
    timing = [
        _row("P-true-c", "s", step_ms=(50.0,) * 10),  # sliding p99 50 ms: fails G4
        _row("P-online-c", "s", step_ms=(2.0,) * 10),
    ]
    report = render_report(
        _rows(), title="t", header=[], timing_rows=timing, timing_source="`g4-solo.json`"
    )
    g4 = report[report.index("| G4 Row |") :].split("\n\n")[0].splitlines()[2:]
    assert g4 == [
        "| P-true-c | nominal | – | 50.00 | 50.0 | FAIL |",
        "| P-true-d | nominal | – | – | – | not played |",
        "| P-online-c | nominal | – | 2.00 | 2.0 | pass |",
        "| P-online-d | nominal | – | – | – | not played |",
    ], "the solo run's rows, not the comparison's, every planner named"
    assert "G4 is judged from the solo timing run, `g4-solo.json`" in report


def test_without_solo_timing_the_report_says_g4_is_not_judged_from_a_solo_run():
    report = render_report(_rows(), title="t", header=[])
    assert "not the solo timing run G4 is judged from" in report


def test_a_nominal_planner_row_missing_from_the_run_is_not_played_for_g4():
    report = render_report([_row("P-online-d", "s")], title="t", header=[])
    g4 = report[report.index("| G4 Row |") :].split("\n\n")[0].splitlines()[2:]
    assert [line.split(" | ")[0] for line in g4] == [
        "| P-true-c",
        "| P-true-d",
        "| P-online-c",
        "| P-online-d",
    ]
    assert sum(line.endswith("| not played |") for line in g4) == 3


@pytest.mark.parametrize("continuous", [True, False])
def test_the_online_planner_clears_the_false_walls_that_stalled_layout_10102(continuous):
    """Tuning layout 10102 stalled both online planners until they timed out: cone arcs of the
    sonars wrote walls into open space, and readings beyond the map range, which would have
    cleared them, were dropped (CHANGELOG.md, 2026-11-22)."""
    env = NavigationGymEnv(continuous=continuous)
    try:
        record = play(env, PlannerController("online"), 10102)
    finally:
        env.close()
    assert record.success, f"{'continuous' if continuous else 'discrete'} actions stalled"


# ---------------------------------------------------------------------------
# families in the report
# ---------------------------------------------------------------------------

# sha256 of the HC-SR04-only reports as the code rendered them before the lidar rows (c02d704):
# a run of P rows and policies reports byte for byte as it did. Produced by c02d704's
# render_report on these fixtures (the cases below, title "t"); to regenerate, check out that
# commit and print hashlib.sha256(report.encode()).hexdigest() for each case.
P_ONLY_REPORTS = {
    "no timing": "6d13da40e3c4928603c426656e592d550d3681f211e738e4280088da70cb9a9e",
    "solo timing": "b06114cb774ab48c703dda5e11a8e0f3795ceee3bd5a30db127b75f109c5bed4",
    "policies only": "c9f1cd9ac62058862fef50afcdc908c4b5da11e2cce0cfd7832ac7408c11fd1a",
}


def _p_timing():
    return [
        _row(n, "s", step_ms=(2.0,) * 10)
        for n in ("P-true-c", "P-true-d", "P-online-c", "P-online-d")
    ]


@pytest.mark.parametrize("case", list(P_ONLY_REPORTS))
def test_an_hc_sr04_only_report_is_byte_for_byte_what_it_was(case):
    if case == "policies only":
        report = render_report([_row("TD3 s1", "ss")], title="t", header=[])
    else:
        timing = {"timing_rows": _p_timing(), "timing_source": "`g4-solo.json`"}
        report = render_report(
            _rows(),
            title="t",
            header=[("Seeds", "0 to 3")],
            **(timing if case == "solo timing" else {}),
        )
    assert hashlib.sha256(report.encode()).hexdigest() == P_ONLY_REPORTS[case], (
        "the published HC-SR04 report format changed"
    )


# sha256 of the lidar-only reports as the code rendered them before the SLAM rows (07879b4): a run
# of L rows reports byte for byte as it did. Produced by 07879b4's render_report on these fixtures
# (the cases below, title "t"); to regenerate, check out that commit and print
# hashlib.sha256(report.encode()).hexdigest() for each case.
L_ONLY_REPORTS = {
    "no timing": "e8f074521024e628c21b08745f01932c84d5173deaae8014cb40008ca0837259",
    "solo timing": "6c31cb33e83d4496be72e87d5061b31c89ea765766501d4be268098cd91b0e13",
}


def _l_only_rows():
    return [
        _row("L-true-c", "ssss", time=3.0),
        _row("L-true-d", "ssss", time=3.2),
        _row("L-online-c", "ssst", time=4.0),
        _row("L-online-c", "sttt", "sensor_noise_std", 0.4, time=6.0),
        _row("L-online-d", "sstt", time=4.5),
    ]


@pytest.mark.parametrize("case", list(L_ONLY_REPORTS))
def test_a_lidar_only_report_is_byte_for_byte_what_it_was(case):
    timing = {
        "timing_rows": [
            _row(n, "s", step_ms=(2.0,) * 10)
            for n in ("L-true-c", "L-true-d", "L-online-c", "L-online-d")
        ],
        "timing_source": "`l4-solo.json`",
    }
    report = render_report(
        _l_only_rows(),
        title="t",
        header=[("Seeds", "0 to 3")],
        **(timing if case == "solo timing" else {}),
    )
    assert hashlib.sha256(report.encode()).hexdigest() == L_ONLY_REPORTS[case], (
        "the published lidar report format changed"
    )


def _section(report, start):
    """The lines of ``report`` from the line starting with ``start`` to the next blank line."""
    lines = report.splitlines()
    first = next(i for i, line in enumerate(lines) if line.startswith(start))
    end = next((i for i in range(first, len(lines)) if not lines[i]), len(lines))
    return lines[first:end]


def _lidar_rows():
    return [
        _row("P-true-c", "ssss", time=3.0),
        _row("L-true-c", "ssss", time=3.0),
        _row("L-online-c", "ssst", time=4.0),
        _row("L-online-c", "sttt", "sensor_noise_std", 0.4, time=6.0),
        _row("TD3 s1", "ssss", time=2.0),
    ]


def test_a_report_with_lidar_rows_gates_each_family_and_gives_the_time_to_goal():
    timing = [
        _row(n, "s", step_ms=(2.0,) * 10)
        for n in ("L-true-c", "L-true-d", "L-online-c", "L-online-d")
    ]
    report = render_report(
        [*_lidar_rows(), _row("P-online-c", "ssss")],
        title="t",
        header=[],
        timing_rows=timing,
        timing_source="`l4-solo.json`",
    )
    assert "### HC-SR04 rows (P)" in report and "### Lidar rows (L)" in report
    assert "| L1 | L-true-c | 100.0% (4/4) | 0 (0.0%) | 0.200 | yes | pass |" in report
    assert "| L3c | L-online-c | 75.0% (3/4) | 0 (0.0%) | 0.200 | – | FAIL |" in report
    assert "| L2 | L-true-d | – | – | – | – | not played |" in report
    assert "| G1 | P-true-c | 100.0% (4/4) | 0 (0.0%) | 0.200 | pass |" in report
    assert "L4 is judged from the solo timing run, `l4-solo.json`" in report
    assert _section(report, "| L4 Row |")[2:] == [
        "| L-true-c | nominal | – | 2.00 | 2.0 | pass |",
        "| L-true-d | nominal | – | 2.00 | 2.0 | pass |",
        "| L-online-c | nominal | – | 2.00 | 2.0 | pass |",
        "| L-online-d | nominal | – | 2.00 | 2.0 | pass |",
    ]
    # The P family has no solo rows here: its G4 is the run's own step times, and says so.
    g4 = report[report.index("| G4 Row |") - 400 : report.index("| G4 Row |")]
    assert "not the solo timing run G4 is judged from" in g4
    rows = _section(report, "| Row |")
    assert rows[0].endswith("| Time to Goal, median (s) |")
    assert "| L-online-c | nominal | – | 4 | 75.0% (30.1–95.4) |" in report
    assert next(r for r in rows if r.startswith("| L-online-c | nominal")).endswith("| 4.0 |")
    assert next(r for r in rows if "sensor_noise_std" in r).endswith("| 6.0 |")


def test_a_lidar_only_report_has_no_hc_sr04_gates():
    report = render_report(_lidar_rows()[1:3], title="t", header=[])
    assert "G1" not in report and "| G4 Row |" not in report
    assert "### " not in report, "one family needs no sub-heading"
    assert "L1" in report and "| L4 Row |" in report


def test_a_policy_is_never_paired_with_a_lidar_planner():
    """The trained policies read the HC-SR04: a lidar planner is not their like-for-like rival."""
    report = render_report(_lidar_rows(), title="t", header=[])
    assert "| TD3 s1 | P-true-c | nominal |" in report
    assert "| TD3 s1 | L-" not in report


def test_hc_sr04_true_rows_played_as_l1_l2_references_are_not_judged_by_their_own_gates():
    """PLAN-6's job (c) plays only P-true-c and P-true-d, for L1 and L2's episode check."""
    rows = [
        _row("P-true-c", "ssss"),
        _row("P-true-d", "ssss"),
        _row("L-true-c", "ssss"),
        _row("L-online-c", "ssss"),
    ]
    report = render_report(rows, title="t", header=[])
    assert "| G1 |" not in report and "| G4 Row |" not in report and "### " not in report
    assert "P-true-c, P-true-d played as references only" in report
    assert "| L1 | L-true-c | 100.0% (4/4) | 0 (0.0%) | 0.200 | yes | pass |" in report
    with_online = render_report([*rows, _row("P-online-c", "ssss")], title="t", header=[])
    assert "| G1 | P-true-c |" in with_online, "a P row of its own makes the family judged"


# ---------------------------------------------------------------------------
# the SLAM rows in the report
# ---------------------------------------------------------------------------


def _slam_episodes():
    """Four S episodes: two reached (one diverged past 0.15 m), one lost, one timed out at
    exactly 0.15 m (not a divergence)."""
    return (
        _record(0, time=3.3, position_error=(0.03, 0.04), heading_error=(0.1, 0.1)),
        _record(1, time=3.3, position_error=(0.10, 0.16), heading_error=(0.0, 0.2)),
        _record(2, success=False, halted=True, position_error=(0.2,), heading_error=(0.3,)),
        _record(3, success=False, position_error=(DIVERGENCE_M,), heading_error=(0.0,)),
    )


def _slam_rows():
    return [
        _row("L-true-c", "ssss", time=3.0),
        Row("S-slam-c", "planner", "continuous", None, None, _slam_episodes(), 0.1),
    ]


def test_the_divergence_threshold_is_the_radius_plus_the_continuous_margin():
    assert pytest.approx(0.1 + TUNED_SETTINGS["continuous"].margin) == DIVERGENCE_M


def test_a_summary_counts_lost_and_undetected_divergences_and_pools_pose_errors():
    s = summarize(_slam_episodes())
    rmse = [math.sqrt((0.03**2 + 0.04**2) / 2), math.sqrt((0.1**2 + 0.16**2) / 2), 0.2, 0.15]
    assert (s.halted, s.divergences, s.timeouts) == (1, 1, 1), "the halting act is not counted"
    assert s.pose_rmse_mean == pytest.approx(np.mean(rmse))
    assert s.pose_rmse_p95 == pytest.approx(np.quantile(rmse, 0.95))
    assert s.pose_error_max == pytest.approx(0.2)
    heading = [0.1, math.sqrt(0.2**2 / 2), 0.3, 0.0]
    assert s.heading_rmse_mean == pytest.approx(np.mean(heading))
    plain = summarize(_records("ss"))
    assert (plain.halted, plain.divergences) == (0, 0)
    assert math.isnan(plain.pose_rmse_mean) and math.isnan(plain.pose_error_max)


@pytest.mark.parametrize(
    ("errors", "counted"),
    [((0.2, 0.05), True), ((0.05, 0.2), False), ((0.1, 0.16, 0.05), True)],
    ids=["diverged, then halted", "diverged at the halting act", "diverged mid-episode"],
)
def test_a_halted_episode_counts_as_undetected_when_it_diverged_before_its_halting_act(
    errors, counted
):
    record = _record(0, success=False, halted=True, position_error=errors)
    assert summarize([record]).divergences == int(counted)


def test_a_report_with_slam_rows_gives_their_lost_divergences_and_pose_errors():
    report = render_report(_slam_rows(), title="t", header=[])
    table = _section(report, "| Row |")
    assert table[0].endswith(
        "| Time to Goal, median (s) | Lost | Undetected Divergences | Pose RMSE, mean (m) "
        "| Pose RMSE p95 (m) | Pose Error Max (m) | Heading RMSE, mean (rad) |"
    )
    assert len(table[1].split("|")) == len(table[0].split("|"))
    s = summarize(_slam_episodes())
    assert table[2].startswith("| L-true-c |") and table[2].endswith("| – | – | – | – | – | – |")
    assert table[3].startswith("| S-slam-c | nominal | – | 4 | 50.0% ")
    assert table[3].endswith(
        f"| 3.3 | 1 | 1 | {s.pose_rmse_mean:.3f} | {s.pose_rmse_p95:.3f} | 0.200 "
        f"| {s.heading_rmse_mean:.3f} |"
    )
    assert "| 0 | 1 |" in table[3], "no collision, one timeout: the lost episode is not one"


def test_the_slam_rows_are_paired_with_the_true_pose_and_map_rows_of_their_action_kind():
    rows = [
        *_slam_rows(),
        _row("S-slam-d", "stts", actions="discrete", time=4.0),
        _row("S-slam-c-noisy", "ssss", time=3.0),
    ]
    report = render_report(rows, title="t", header=[])
    assert "## SLAM against the true pose and map" in report
    assert "SLAM is given the layout's true start pose, which defines its map frame" in report
    table = _section(report, "| SLAM Row | Reference |")
    assert table[2:] == [
        "| S-slam-c | L-true-c | 2 | 0 | 2 | 0.500 | 3.3 / 3.0 | 1.100 |",
        "| S-slam-d | L-true-d | – | – | – | – | – | not played |",
        "| S-slam-c-noisy | L-true-c | 4 | 0 | 0 | 1.000 | 3.0 / 3.0 | 1.000 |",
    ]


def _unregistered(monkeypatch):
    """The S family as PR 2 had it: no gate and no speed bound, its rows reported only."""
    unregistered = dataclasses.replace(
        GATE_SETS["S"],
        registered="Not registered yet: reported only",
        gates=(),
        speed_bounds=None,
        reported_references={"S-slam-c": "L-true-c", "S-slam-c-noisy": "L-true-c"},
    )
    monkeypatch.setitem(GATE_SETS, "S", unregistered)


def test_true_rows_played_as_slam_references_are_not_judged_by_the_lidar_gates():
    report = render_report(_slam_rows(), title="t", header=[])
    gates = report.split("## Gates", 1)[1].split("\n## ", 1)[0]
    assert "L-true-c played as references only" in gates
    assert "| L1 |" not in gates and "| L4 Row |" not in gates and "### " not in gates
    assert "S-slam-c-noisy" not in gates, "the noisy start is reported only: no gate, no S4 row"


def test_a_family_without_registered_gates_is_reported_only(monkeypatch):
    _unregistered(monkeypatch)
    report = render_report(_slam_rows(), title="t", header=[])
    gates = report.split("## Gates", 1)[1].split("\n## ", 1)[0]
    assert "Not registered yet: reported only." in gates and "| Gate |" not in gates
    assert "| S-slam-c | nominal | – | 1.00 | 1.0 | reported only |" in gates


def test_without_slam_rows_the_report_has_no_slam_columns_or_section():
    report = render_report(_lidar_rows(), title="t", header=[])
    assert "Pose RMSE" not in report and "SLAM against" not in report


#: The S gates as the maintainer registered them (2026-12-03, after the tuning run on layouts
#: 10000 to 10199, before layouts 70000 to 70499 were read; ~/rl-experiments/nogt/GATES-REGISTERED.md).
REGISTERED_S_GATES = tuple(
    gate
    for kind, ratio, mean, p95 in (("c", 1.016, 0.0232, 0.0356), ("d", 1.043, 0.0233, 0.0330))
    for gate in (
        Gate(f"S1{kind}", f"S-slam-{kind}", min_success=0.982),
        Gate(f"S2{kind}", f"S-slam-{kind}", max_collision_rate=0.0, min_clearance=0.05),
        Gate(
            f"S3{kind}",
            f"S-slam-{kind}",
            reference=f"L-true-{kind}",
            max_time_ratio=ratio,
        ),
        Gate(f"S5{kind}", f"S-slam-{kind}", max_pose_rmse_mean=mean, max_pose_rmse_p95=p95),
        Gate(f"S6{kind}", f"S-slam-{kind}", max_divergences=5),
    )
)


def test_the_slam_gates_are_the_registered_ones():
    s = GATE_SETS["S"]
    assert s.gates == REGISTERED_S_GATES
    assert (s.speed_gate, s.speed_bounds, s.time_to_goal) == ("S4", (22.0, 100.0), True)
    assert "2026-12-03" in s.registered and "10000 to 10199" in s.registered


def test_a_familys_references_come_from_its_gates_and_its_reported_rows():
    assert GATE_SETS["S"].references == {
        "S-slam-c": "L-true-c",
        "S-slam-d": "L-true-d",
        "S-slam-c-noisy": "L-true-c",
    }
    assert GATE_SETS["S"].reported_references == {"S-slam-c-noisy": "L-true-c"}
    assert GATE_SETS["P"].references == GATE_SETS["L"].references == {}
    with pytest.raises(ValueError, match="S-slam-c"):
        dataclasses.replace(GATE_SETS["S"], reported_references={"S-slam-c": "L-true-d"})
    two = (Gate("A", "S-slam-c", reference="L-true-c"), Gate("B", "S-slam-c", reference="P-true-c"))
    with pytest.raises(ValueError, match="S-slam-c"):
        dataclasses.replace(GATE_SETS["S"], gates=two)


def _verdict(name, rows):
    (verdict,) = [v for v in gate_verdicts(rows) if v.gate.name == name]
    return verdict


@pytest.mark.parametrize(
    ("successes", "passed"), [(500, True), (491, True), (490, False)], ids=["all", "491", "490"]
)
def test_s1_bounds_the_success_rate_whatever_the_failures(successes, passed):
    """Lost, timed-out and collided episodes all fail S1 (it bounds no collision itself)."""
    failures = 500 - successes
    lost = [_record(i, success=False, halted=True) for i in range(failures // 2)]
    collided = [_record(i, success=False, collision=True) for i in range(failures // 2, failures)]
    reached = [_record(i) for i in range(failures, 500)]
    row = Row("S-slam-c", "planner", "continuous", None, None, (*lost, *collided, *reached), 0.1)
    assert _verdict("S1c", {"S-slam-c": row}).passed is passed


@pytest.mark.parametrize(
    ("outcomes", "clearance_value", "passed"),
    [("ssss", 0.15, True), ("ssss", 0.1499, False), ("sssc", 0.2, False), ("sstt", 0.15, True)],
    ids=["at r + 0.05", "below", "a collision", "timeouts are S1's"],
)
def test_s2_asks_for_no_collision_and_a_clearance_of_r_plus_the_margin(
    outcomes, clearance_value, passed
):
    row = _row("S-slam-d", outcomes, actions="discrete", min_clearance=clearance_value)
    assert _verdict("S2d", {"S-slam-d": row}).passed is passed


@pytest.mark.parametrize(
    ("kind", "time", "passed"),
    [("c", 3.048, True), ("c", 3.051, False), ("d", 3.129, True), ("d", 3.132, False)],
)
def test_s3_bounds_the_median_time_ratio_against_the_true_pose_and_map_row(kind, time, passed):
    rows = {
        f"S-slam-{kind}": _row(f"S-slam-{kind}", "ssss", time=time),
        f"L-true-{kind}": _row(f"L-true-{kind}", "ssss", time=3.0),
    }
    verdict = _verdict(f"S3{kind}", rows)
    assert verdict.time_ratio == pytest.approx(time / 3.0)
    assert verdict.passed is passed
    assert not _verdict(f"S3{kind}", {f"S-slam-{kind}": rows[f"S-slam-{kind}"]}).passed, (
        "the reference not played: the gate fails"
    )


def _rmse_row(name, rmses):
    """Episodes of one act each, so each episode's RMSE is its one error."""
    episodes = tuple(_record(i, position_error=(e,)) for i, e in enumerate(rmses))
    return Row(name, "planner", "continuous", None, None, episodes, 0.1)


@pytest.mark.parametrize(
    ("rmses", "passed"),
    [
        ([0.0232] * 100, True),  # mean at the bound (and p95 below 35.6 mm)
        ([0.02321] * 100, False),  # mean over
        ([0.01] * 90 + [0.0356] * 10, True),  # p95 at the bound
        ([0.01] * 90 + [0.0357] * 10, False),  # p95 over
        ([], False),  # no estimate: nothing to judge, so no pass
    ],
    ids=["mean at", "mean over", "p95 at", "p95 over", "no errors"],
)
def test_s5_bounds_the_mean_and_95th_percentile_of_the_per_episode_position_rmse(rmses, passed):
    row = _rmse_row("S-slam-c", rmses) if rmses else _row("S-slam-c", "ss")
    assert _verdict("S5c", {"S-slam-c": row}).passed is passed


@pytest.mark.parametrize(("diverged", "passed"), [(5, True), (6, False)])
def test_s6_allows_at_most_five_undetected_divergences(diverged, passed):
    episodes = [
        _record(i, position_error=(0.2 if i < diverged else 0.02,), halted=False)
        for i in range(500)
    ]
    row = Row("S-slam-d", "planner", "discrete", None, None, tuple(episodes), 0.1)
    assert _verdict("S6d", {"S-slam-d": row}).passed is passed


@pytest.mark.parametrize(
    ("step_ms", "passed"),
    [((22.0,) * 10, True), ((22.01,) * 10, False), ((1.0,) * 9 + (100.0,), True),
     ((1.0,) * 9 + (100.5,), False)],
)  # fmt: skip
def test_s4_bounds_the_sliding_p99_at_22_ms_and_every_step_at_100_ms(step_ms, passed):
    summary = summarize([_record(0, step_ms=step_ms)])
    assert speed_verdict(summary, GATE_SETS["S"].speed_bounds).passed is passed


def test_the_report_judges_the_slam_gates_with_their_measures():
    rows = [
        _row("L-true-c", "ssss", time=3.0),
        _rmse_row("S-slam-c", [0.02, 0.02, 0.02, 0.2]),
    ]
    report = render_report(rows, title="t", header=[])
    gates = report.split("## Gates", 1)[1].split("\n## ", 1)[0]
    assert "Not registered yet" not in gates
    assert "- **S5c** (S-slam-c): pose RMSE mean ≤ 23.2 mm, its 95th percentile ≤ 35.6 mm" in gates
    assert "- **S6c** (S-slam-c): undetected divergences ≤ 5" in gates
    assert "- **S1c** (S-slam-c): success ≥ 98.2%" in gates
    assert "- **S2c** (S-slam-c): no collision, min clearance ≥ r + 0.05 m" in gates
    assert (
        "- **S4** (each planner's nominal row): the 99th percentile of the 10-step sliding mean "
        "≤ 22 ms and every step ≤ 100 ms"
    ) in gates
    header = (
        "| Gate | Row | Success | Collisions | Min Clearance (m) | Time Ratio "
        "| Pose RMSE Mean / p95 (mm) | Undetected Divergences | Verdict |"
    )
    assert header in gates
    mean = (0.06 + 0.2) / 4 * 1e3
    p95 = np.quantile([0.02, 0.02, 0.02, 0.2], 0.95) * 1e3
    assert (
        f"| S5c | S-slam-c | 100.0% (4/4) | 0 (0.0%) | 0.200 | – | {mean:.2f} / {p95:.2f} "
        "| 1 | FAIL |"
    ) in gates
    assert (
        f"| S6c | S-slam-c | 100.0% (4/4) | 0 (0.0%) | 0.200 | – | {mean:.2f} / {p95:.2f} "
        "| 1 | pass |"
    ) in gates
    assert "| S3c | S-slam-c | 100.0% (4/4) | 0 (0.0%) | 0.200 | 0.333 |" in gates
    assert "| S1d | S-slam-d | – | – | – | – | – | – | not played |" in gates
    assert "| S-slam-c | nominal | – | 1.00 | 1.0 | pass |" in gates


def test_each_family_has_its_own_speed_bounds():
    assert GATE_SETS["P"].speed_bounds == GATE_SETS["L"].speed_bounds == (15.0, 100.0)
    summary = summarize([_record(0, step_ms=(20.0,) * 10)])
    assert not speed_verdict(summary).passed, "G4 and L4: 15 ms"
    assert speed_verdict(summary, (25.0, 100.0)).passed
    assert not speed_verdict(summarize([_record(0, step_ms=(101.0,))]), (25.0, 100.0)).passed


def test_a_gate_with_a_reference_bounds_the_median_time_ratio_on_common_successes(monkeypatch):
    gate = Gate("X3", "S-slam-c", 0.5, 0.0, None, reference="L-true-c", max_time_ratio=1.1)
    assert gate.bound_text() == (
        "success ≥ 50%, no collision, median time ≤ 1.1 × L-true-c's on common successes"
    )
    monkeypatch.setitem(GATE_SETS, "S", dataclasses.replace(GATE_SETS["S"], gates=(gate,)))
    reference = _row("L-true-c", "ssss", time=3.0)

    def verdict(time, played=True):
        rows = {"S-slam-c": _row("S-slam-c", "ssst", time=time)}
        if played:
            rows["L-true-c"] = reference
        (v,) = [v for v in gate_verdicts(rows) if v.gate.name == "X3"]
        return v

    assert verdict(3.3).passed and verdict(3.3).time_ratio == pytest.approx(1.1)
    assert not verdict(3.4).passed
    assert verdict(3.0, played=False).time_ratio is None and not verdict(3.0, False).passed
    report = render_report([reference, _row("S-slam-c", "ssst", time=3.4)], title="t", header=[])
    assert "| X3 | S-slam-c | 75.0% (3/4) | 0 (0.0%) | 0.200 | 1.133 | FAIL |" in report
    assert "L-true-c played as references only" in report
