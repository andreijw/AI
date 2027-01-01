"""rl_navigation.exploration_comparison: the frontier explorer's evaluation harness: the rows'
doubles (the true pose, the true map's knowledge), the hand-built arenas, the episode's figures,
the records, the summaries and pairings, and the report."""

import dataclasses
import inspect
import json
import math

import numpy as np
import pytest

from rl_navigation.exploration_comparison import (
    EDGE_CASES,
    ROWS,
    Case,
    ExplorationRecord,
    OracleMap,
    Row,
    TruePoseSlam,
    coverage,
    coverage_region,
    layout_case,
    load_records,
    map_scores,
    merge_records,
    pair,
    render_report,
    run_episode,
    save_records,
    summarize,
)
from rl_navigation.exploration_comparison import records as records_module
from rl_navigation.exploration_comparison import rows as rows_module
from rl_navigation.gym_env import NavigationGymEnv
from rl_navigation.mapping.evaluation import SCORE_RESOLUTION, dilate, score_cells, true_maps
from rl_navigation.planning import PLANNING_RESOLUTION, NavigatorParams, TrueMap
from rl_navigation.planning.explorer import ExplorerParams
from rl_navigation.sim import Arena, WheelOdometry, World, lidar
from rl_navigation.slam import ScanMatchSettings
from tests.helpers import slam_grid_at, spy_grid_reads

RES = 0.05


# ---------------------------------------------------------------------------
# What is scored: the drivable region and a map's figures
# ---------------------------------------------------------------------------


def test_the_coverage_region_is_what_the_robot_can_reach_and_see_up_close():
    """A room behind a 0.15 m gap is out of reach: not in the region. Obstacle cells never are."""
    arena = Arena(4.0, 2.0, boxes=[[1.95, 0.0, 2.05, 0.925], [1.95, 1.075, 2.05, 2.0]])
    region = coverage_region(arena, RES, 0.1, [0.5, 1.0])
    touching = true_maps(arena, RES).touching
    assert not (region & touching).any()
    assert region[20, 10], "the start's cell"
    assert not region[:, 42:].any(), "the room behind the gap"
    assert region[:, 36:39].any(), "the face of the wall, up to the robot's reach"


def test_a_perfect_map_scores_one_and_an_empty_one_covers_nothing():
    arena = Arena(3.0, 3.0, boxes=[[1.0, 1.0, 1.6, 1.6]])
    region = coverage_region(arena, RES, 0.1, [0.5, 0.5])
    touching = true_maps(arena, RES).touching
    perfect = np.where(touching, 1.0, -1.0)
    scores = map_scores(perfect, np.ones(perfect.shape, dtype=bool), arena, region)
    for name in ("coverage", "occupied_precision", "free_precision", "surface_recall"):
        assert scores[name] == pytest.approx(1.0), name
    empty = map_scores(np.zeros_like(perfect), np.zeros(perfect.shape, dtype=bool), arena, region)
    assert empty["coverage"] == 0.0 and math.isnan(empty["occupied_precision"])
    undecided = map_scores(
        np.zeros_like(perfect), np.ones(perfect.shape, dtype=bool), arena, region
    )
    assert undecided["coverage"] == 0.0, "a cell seen but at log-odds 0 is not known free"


def test_the_uncovered_region_splits_into_cells_never_seen_and_cells_seen_but_not_free():
    """A pocket the lidar never reached and a wall drawn a cell too thick are both uncovered;
    the split tells them apart, as shares of the region that add up to what coverage misses."""
    arena = Arena(3.0, 3.0, boxes=[[1.0, 1.0, 1.6, 1.6]])
    region = coverage_region(arena, RES, 0.1, [0.5, 0.5])
    touching = true_maps(arena, RES).touching
    logs = np.where(touching, 1.0, -1.0)
    seen = np.ones(logs.shape, dtype=bool)
    pocket = np.zeros_like(region)
    pocket[50:52, 50:55] = True  # 10 cells the lidar never reached
    blur = np.zeros_like(region)
    blur[18, 22:28] = True  # 6 cells beside the box, mapped occupied
    assert region[pocket].all() and region[blur].all(), "both are in the region"
    assert not region[30, 26], "a cell inside the box is not"
    seen[pocket] = False
    logs[pocket] = 2.0  # never seen: its log-odds do not matter
    logs[blur] = 1.0
    seen[30, 26] = False  # unseen, but outside the region: not counted
    scores = map_scores(logs, seen, arena, region)
    n = region.sum()
    assert scores["never_seen"] == pytest.approx(10 / n), "the pocket's 10 cells"
    assert scores["seen_not_free"] == pytest.approx(6 / n), "the blurred wall's 6 cells"
    assert scores["never_seen"] + scores["seen_not_free"] == pytest.approx(
        1.0 - scores["coverage"]
    ), "the two parts make up exactly what coverage misses"


def test_the_split_of_a_perfect_an_empty_and_an_undecided_map():
    arena = Arena(3.0, 3.0, boxes=[[1.0, 1.0, 1.6, 1.6]])
    region = coverage_region(arena, RES, 0.1, [0.5, 0.5])
    perfect = np.where(true_maps(arena, RES).touching, 1.0, -1.0)
    everywhere, nowhere = np.ones(perfect.shape, dtype=bool), np.zeros(perfect.shape, dtype=bool)
    split = [
        (s["never_seen"], s["seen_not_free"])
        for s in (
            map_scores(perfect, everywhere, arena, region),
            map_scores(np.zeros_like(perfect), nowhere, arena, region),
            map_scores(np.zeros_like(perfect), everywhere, arena, region),
        )
    ]
    assert split == [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)], (
        "a perfect map leaves nothing uncovered; an empty one has seen nothing; a map seen "
        "everywhere at log-odds 0 has seen every cell and mapped none free"
    )
    empty = map_scores(perfect, everywhere, arena, np.zeros_like(region))
    assert math.isnan(empty["never_seen"]) and math.isnan(empty["seen_not_free"]), (
        "an empty region has no share to split"
    )


def test_free_precision_faults_free_cells_inside_an_obstacle_only():
    """A cell within half a cell of the box but with its centre outside may be mapped free; one
    with its centre inside may not."""
    arena = Arena(3.0, 3.0, boxes=[[1.0, 1.0, 1.6, 1.6]])
    region = coverage_region(arena, RES, 0.1, [0.5, 0.5])
    truth = true_maps(arena, RES)
    assert truth.touching[19, 25] and not truth.inside[19, 25]
    edge = np.where(truth.touching, 1.0, -1.0)
    edge[19, 25] = -1.0
    seen = np.ones(edge.shape, dtype=bool)
    assert map_scores(edge, seen, arena, region)["free_precision"] == 1.0
    inner = np.where(truth.touching, 1.0, -1.0)
    inner[26, 26] = -1.0
    assert map_scores(inner, seen, arena, region)["free_precision"] < 1.0


def test_surface_recall_counts_only_the_surfaces_next_to_the_region():
    """Behind a 0.15 m gap the robot cannot pass: a perfect map of its own side recalls every
    surface it could have seen, whatever it left unknown beyond."""
    arena = Arena(4.0, 2.0, boxes=[[1.95, 0.0, 2.05, 0.925], [1.95, 1.075, 2.05, 2.0]])
    region = coverage_region(arena, RES, 0.1, [0.5, 1.0])
    truth = true_maps(arena, RES)
    own_side = np.where(truth.touching, 1.0, -1.0)
    own_side[:, 43:] = 0.0
    seen = np.zeros(own_side.shape, dtype=bool)
    seen[:, :43] = True
    assert map_scores(own_side, seen, arena, region)["surface_recall"] == 1.0


GAPPED = Arena(3.0, 2.0, boxes=[[1.0, 0.6, 1.6, 1.2], [2.2, 0.0, 2.3, 1.4]])


def noisy_map():
    """``GAPPED``'s true map with 60 % of its 5 cm cells redrawn at random and 10 % unseen, and
    the region from ``(0.5, 0.5)``."""
    rng = np.random.default_rng(7)
    logs = np.where(true_maps(GAPPED, RES).touching, 1.0, -1.0)
    redrawn = rng.random(logs.shape) < 0.6
    logs[redrawn] = rng.choice([-1.0, 0.0, 1.0], size=int(redrawn.sum()))
    return logs, rng.random(logs.shape) < 0.9, coverage_region(GAPPED, RES, 0.1, [0.5, 0.5])


def test_a_5cm_maps_figures_are_what_they_were_before_finer_maps_were_scored():
    """Golden figures, computed on develop before a map finer than the region could be scored."""
    logs, seen, region = noisy_map()
    assert map_scores(logs, seen, GAPPED, region) == {
        "coverage": 0.5478443743427971,
        "occupied_precision": 0.5362962962962963,
        "free_precision": 0.9698314108251996,
        "surface_recall": 0.9802631578947368,
        "cell_accuracy": 0.7813664596273292,
        "never_seen": 0.09831756046267087,
        "seen_not_free": 0.3538380651945321,
    }
    assert score_cells(logs, seen, true_maps(GAPPED, RES)) == {
        "observed_free_share": 0.9016824395373291,
        "cell_accuracy": 0.7813664596273292,
        "occupied_precision": 0.5362962962962963,
        "surface_recall": 0.9802631578947368,
        "false_free_cells": 21.0,
    }


def split(grid, k):
    """Each cell of ``grid`` as the ``k x k`` cells of a map ``k`` times finer."""
    return np.asarray(grid).repeat(k, axis=0).repeat(k, axis=1)


@pytest.mark.parametrize("k", [2, 3])
def test_a_map_split_k_by_k_scores_on_the_5cm_region_as_the_map_it_was_split_from(k):
    logs, seen, region = noisy_map()
    fine_logs, fine_seen = split(logs, k), split(seen, k)
    assert map_scores(fine_logs, fine_seen, GAPPED, region) == map_scores(
        logs, seen, GAPPED, region
    )
    assert coverage(fine_logs, fine_seen, region) == coverage(logs, seen, region)


def test_a_finer_map_covers_a_region_cell_by_area():
    """Two of a region cell's four 2.5 cm cells unseen and two of another's mapped occupied: half
    a cell never seen, half a cell seen not free, one cell short of full coverage."""
    arena = Arena(3.0, 3.0, boxes=[[1.0, 1.0, 1.6, 1.6]])
    region = coverage_region(arena, RES, 0.1, [0.5, 0.5])
    assert region[10, 10] and region[40, 40]
    logs = split(np.where(true_maps(arena, RES).touching, 1.0, -1.0), 2)
    seen = np.ones(logs.shape, dtype=bool)
    seen[20:22, 20] = False  # the left half of region cell (10, 10)
    logs[80, 80:82] = 1.0  # the lower half of region cell (40, 40)
    scores = map_scores(logs, seen, arena, region)
    n = region.sum()
    assert scores["coverage"] == pytest.approx(1.0 - 1.0 / n)
    assert scores["never_seen"] == pytest.approx(0.5 / n)
    assert scores["seen_not_free"] == pytest.approx(0.5 / n)
    assert scores["never_seen"] + scores["seen_not_free"] == pytest.approx(1.0 - scores["coverage"])
    assert coverage(logs, seen, region) == scores["coverage"]


@pytest.mark.parametrize(
    ("arena", "region_of"),
    [(Arena(3.02, 3.0), Arena(3.02, 3.0)), (Arena(3.0, 2.0), Arena(3.0, 3.0))],
    ids=["an arena off the 5 cm lines", "another arena's region"],
)
def test_a_region_that_is_not_the_arenas_own_is_refused(arena, region_of):
    """The true maps are drawn at the region's resolution, the arena's width over its columns:
    a 3.02 m arena's region (60 x 61 cells of 5 cm) gives a 61 x 61 true map at 4.95 cm, and a
    3 x 3 m arena's region is not a 3 x 2 m arena's frame."""
    region = coverage_region(region_of, RES, 0.1, [0.5, 0.5])
    logs, seen = np.zeros(region.shape), np.ones(region.shape, dtype=bool)
    with pytest.raises(ValueError, match="region on the arena's frame"):
        map_scores(logs, seen, arena, region)


def test_a_finer_map_recalls_each_surface_cell_next_to_the_region_by_area():
    """The box's left face is the 5 cm column 19 (the region ends at column 18). On a 2.5 cm map
    whose face is drawn one 5 cm cell too deep (2.5 cm columns 38 to 40 free, 41 occupied, over
    5 cm rows 21 to 30), the face cell's far half (column 39) has an occupied cell within one 5 cm
    cell and its near half (column 38) has none, but at the face's two ends, where the corners'
    occupied cells reach it: 8 rows of 2 near cells, 16 of the surface's 2.5 cm cells."""
    arena = Arena(3.0, 3.0, boxes=[[1.0, 1.0, 1.6, 1.6]])
    region = coverage_region(arena, RES, 0.1, [0.5, 0.5])
    truth = true_maps(arena, RES)
    assert truth.surface[21:31, 19].all() and region[21:31, 18].all()
    assert not truth.surface[21:31, 20].any(), "the face is one 5 cm cell deep"
    logs = split(np.where(truth.touching, 1.0, -1.0), 2)
    logs[42:62, 38:41] = -1.0
    scores = map_scores(logs, np.ones(logs.shape, dtype=bool), arena, region)
    near_region = 4 * int((truth.surface & dilate(region)).sum())  # every child of every cell
    assert scores["surface_recall"] == pytest.approx(1.0 - 16 / near_region)


def test_a_map_whose_cells_do_not_nest_in_the_regions_is_refused():
    """A 4 cm map (75 x 75 cells on a 60 x 60 region of 5 cm) has no whole number of cells per
    region cell."""
    arena = Arena(3.0, 3.0)
    region = coverage_region(arena, RES, 0.1, [0.5, 0.5])
    logs, seen = np.zeros((75, 75)), np.ones((75, 75), dtype=bool)
    with pytest.raises(ValueError, match="nest"):
        map_scores(logs, seen, arena, region)
    with pytest.raises(ValueError, match="nest"):
        coverage(logs, seen, region)


# ---------------------------------------------------------------------------
# The rows' doubles
# ---------------------------------------------------------------------------


def test_the_true_pose_double_maps_each_scan_at_the_true_pose():
    arena = Arena(3.0, 3.0)
    sensor = lidar(num_beams=360)
    world = World(arena, sensor, [1.5, 1.5, 0.3], [1.5, 1.5])
    slam = TruePoseSlam(world, sensor, (3.0, 3.0), ScanMatchSettings())
    readings, _ = world.read_sensors(np.random.default_rng(0))
    slam.predict([0.3, -0.2])  # ignored: the pose is the truth's
    update = slam.update(readings)
    assert update.mapped and update.match is None
    np.testing.assert_array_equal(slam.pose, world.pose)
    assert slam.grid.observed.any() and slam.grid.origin == (-1.0, -1.0), "SLAM's own frame"


def test_the_oracle_map_knows_the_cells_a_noise_free_ray_reached_with_true_labels():
    arena = Arena(3.0, 3.0, boxes=[[2.0, 0.0, 2.2, 3.0]])
    sensor = lidar(num_beams=360)
    oracle = OracleMap(arena, sensor, RES)
    world = World(arena, sensor, [1.0, 1.5, 0.0], [1.0, 1.5])
    _, ranges = world.read_sensors(np.random.default_rng(0))
    oracle.update(world.pose, ranges)
    log_odds, observed = oracle.window_state()
    touching = true_maps(arena, RES).touching
    assert observed[30, 20] and not observed[30, 50], "behind the wall is never reached"
    np.testing.assert_array_equal(log_odds[observed] > 0.0, touching[observed])
    assert (log_odds[~observed] == 0.0).all()
    np.testing.assert_array_equal(
        oracle.grid(0.125).blocked, TrueMap(arena, RES).grid(0.125).blocked
    )


# ---------------------------------------------------------------------------
# Episodes, and test 18: the hand-built arenas
# ---------------------------------------------------------------------------


def test_an_episode_records_what_the_explorer_did():
    wall = Arena(3.0, 2.0, boxes=[[1.45, 0.0, 1.55, 1.2]])
    case = Case("wall", wall, (0.5, 0.5, 0.0))
    record = run_episode(ROWS["E-truepose"], case, seed=1)
    assert record.status == "complete" and not record.collided and not record.lost
    assert record.coverage >= 0.95 and record.occupied_precision >= 0.95
    assert record.steps == len(record.step_ms) - 1, "the stopping call drives no step"
    assert record.time == pytest.approx(0.1 * record.steps)
    assert record.distance >= 0.0 and record.least_clearance > 0.1
    assert record.evaluations == len(record.evaluation_step_ms) >= 3
    assert record.position_rmse == 0.0, "the true pose"
    t90, t95, t99 = record.coverage_times
    assert t90 <= t95 <= record.time
    assert t90 < t99, "the first step at each level, not the last"
    assert record.never_seen + record.seen_not_free == pytest.approx(1.0 - record.coverage), (
        "the record splits what coverage misses into cells never seen and cells seen not free"
    )


def test_an_episode_counts_the_steps_the_robot_drove():
    """The explorer drives ``max_steps`` steps; the call that reports the timeout drives none."""
    case = Case("wall", Arena(3.0, 2.0, boxes=[[1.45, 0.0, 1.55, 1.2]]), (0.5, 0.5, 0.0))
    record = run_episode(ROWS["E-truepose"], case, seed=1, max_steps=5)
    assert record.status == "timeout"
    assert record.steps == 5 and record.time == pytest.approx(0.5)
    assert len(record.step_ms) == 6, "every call is timed, the last one too"


#: The two rooms of the hand-built arenas with a 0.32 m opening: the robot (0.2 m) passes with 6 cm
#: to spare on each side, and the map draws it 6 free cells wide, one too few for the half-cell
#: allowance. The start sees little of the far room.
NARROW = Case(
    "narrow",
    Arena(5.0, 3.0, boxes=[[2.45, 0.0, 2.55, 1.34], [2.45, 1.66, 2.55, 3.0]]),
    (0.6, 0.6, 0.0),
)


def test_an_episode_splits_the_least_clearance_into_squeezed_and_other_steps():
    record = run_episode(ROWS["E-truepose"], NARROW, seed=0)
    assert record.status == "complete" and record.coverage > 0.95, "it went through"
    assert 0 < record.squeezed_steps < record.steps
    assert 0.1 < record.squeezed_clearance <= 0.16 < record.least_clearance


def test_an_episode_stopped_early_records_the_far_room_as_never_seen():
    """After 5 steps the start has seen little of the room beyond the opening: that is unseen,
    not mapped occupied."""
    record = run_episode(ROWS["E-truepose"], NARROW, seed=0, max_steps=5)
    assert record.status == "timeout"
    assert record.never_seen > 0.3, f"the far room was never seen: {record.never_seen}"
    assert record.seen_not_free < 0.05, f"the true pose blurs no wall: {record.seen_not_free}"
    assert record.never_seen + record.seen_not_free == pytest.approx(1.0 - record.coverage)


def test_an_episode_that_never_squeezes_says_so():
    record = run_episode(ROWS["E-truepose"], EDGE_CASES[0], seed=0, max_steps=5)
    assert record.squeezed_steps == 0 and math.isnan(record.squeezed_clearance)


def test_the_oracle_never_squeezes():
    """Its map is exact: the radius alone leaves the robot no slack at all."""
    case, sensor = NARROW, lidar(num_beams=36)
    for name, area in (("E-oracle", None), ("E-truepose", 1.5), ("E-slam", 1.5)):
        world = World(case.arena, sensor, case.start, case.start[:2])
        runner = rows_module.make_runner(
            ROWS[name], world, sensor, WheelOdometry(), ExplorerParams()
        )
        assert runner.explorer.params.last_resort_area == area, name


def test_an_episode_on_a_finer_slam_grid_scores_the_grid_on_the_5cm_region(monkeypatch):
    """With SLAM's grid at 2.5 cm, the region stays at the scoring resolution and the episode
    scores the grid's own cells (``grid_window_state``), not what the planner reads."""
    from rl_navigation.exploration_comparison import episodes

    slam_grid_at(monkeypatch, 0.025, 1)
    regions, reads = [], spy_grid_reads(monkeypatch)
    region_of = episodes.coverage_region

    def spied_region(arena, resolution, robot_radius, start):
        regions.append(resolution)
        return region_of(arena, resolution, robot_radius, start)

    monkeypatch.setattr(episodes, "coverage_region", spied_region)
    record = run_episode(ROWS["E-slam"], NARROW, seed=0, max_steps=3)
    assert regions == [SCORE_RESOLUTION]
    assert reads == [0.025] * 4, "the coverage after each of the 3 steps and the final scores"
    assert 0.0 < record.coverage < 1.0
    assert record.never_seen + record.seen_not_free == pytest.approx(1.0 - record.coverage)


def test_the_oracle_maps_at_the_planners_5cm_whatever_slams_grid_is(monkeypatch):
    """``E-oracle`` reads no SLAM: a change of SLAM's grid leaves it as it is."""
    slam_grid_at(monkeypatch, 0.025, 1)
    case, sensor = NARROW, lidar(num_beams=36)
    world = World(case.arena, sensor, case.start, case.start[:2])
    runner = rows_module.make_runner(
        ROWS["E-oracle"], world, sensor, WheelOdometry(), ExplorerParams()
    )
    log_odds, _ = runner.window()
    assert log_odds.shape == true_maps(case.arena, PLANNING_RESOLUTION).touching.shape == (60, 100)


@pytest.mark.parametrize("seed", [12000, 12001])
def test_the_oracles_episode_is_the_same_whatever_slams_grid_is(monkeypatch, seed):
    """Test 16: ``E-oracle`` on two tuning layouts plays the same episode with SLAM's 2.5 cm map
    (the default) as with the 5 cm map before it, every figure but the step times."""
    case = layout_case(seed)
    fine = run_episode(ROWS["E-oracle"], case, seed=seed, max_steps=150)
    slam_grid_at(monkeypatch, 0.05, 2)
    coarse = run_episode(ROWS["E-oracle"], case, seed=seed, max_steps=150)
    untimed = {"step_ms": (), "evaluation_step_ms": ()}
    assert dataclasses.replace(fine, **untimed) == dataclasses.replace(coarse, **untimed)


def test_the_same_seed_plays_the_same_episode():
    case = Case("open", Arena(2.0, 2.0), (0.5, 0.5, 0.0))
    first, second = (run_episode(ROWS["E-slam"], case, seed=3) for _ in range(2))
    assert dataclasses.replace(first, step_ms=(), evaluation_step_ms=()) == dataclasses.replace(
        second, step_ms=(), evaluation_step_ms=()
    )


def test_layouts_come_from_their_own_stream():
    case, again, other = layout_case(12000), layout_case(12000), layout_case(12001)
    assert case.name == "layout 12000" and case.arena.width == 5.0
    assert again.start == case.start and other.start != case.start
    np.testing.assert_array_equal(again.arena.segments, case.arena.segments)
    assert layout_case(7, big=True).arena.width == 10.0


#: Test 18's step caps. Probed 2026-12-08 on the Jetson (E-truepose, each arena's first start):
#: door 48 steps, corridor 61, gap 3 (the first scan sees the left room whole and nothing passes
#: the gap), dropout 48 (no target blacklisted); each cap is 1.5 times that (10 for the gap), about
#: 2.5 s in all.
EDGE_CAPS = {"door": 72, "corridor": 92, "gap": 10, "dropout": 72}


@pytest.mark.parametrize("name", list(EDGE_CAPS))
def test_the_explorer_on_the_true_pose_explores_the_hand_built_arenas(monkeypatch, name):
    """Test 18: the first start of each hand-built arena, on the true pose: through the 0.6 m door
    and the 0.5 m corridor, and never into the room behind the 0.15 m gap, which is complete by the
    stop rule; at 30 % lidar dropout it completes too. The room behind the gap is outside the
    coverage region, so a complete run covers the region without entering it. At the gap the
    robot stops at once, and from one place 1-degree beams leave 2.5 cm cells unseen beyond
    1.43 m: those are all it misses (0.941 covered, 0.059 never seen), none mapped wrong. The
    same run on the 5 cm map covers at least 0.95, so the shortfall is the finer cells', not a
    pocket the explorer left."""
    case = next(c for c in EDGE_CASES if c.name.startswith(name))
    record = run_episode(ROWS["E-truepose"], case, seed=0, max_steps=EDGE_CAPS[name])
    assert record.status == "complete", f"{record.status} after {record.steps} steps"
    assert not record.collided
    if name != "gap":
        assert record.coverage >= 0.95
        return
    assert record.steps <= 5, f"the robot drove {record.steps} steps at the gap"
    assert record.seen_not_free == 0.0
    assert record.coverage >= 0.9
    slam_grid_at(monkeypatch, 0.05, 2)
    coarse = run_episode(ROWS["E-truepose"], case, seed=0, max_steps=EDGE_CAPS[name])
    assert coarse.status == "complete" and coarse.steps <= 5
    assert coarse.coverage >= 0.95


# ---------------------------------------------------------------------------
# Records, summaries, pairings, the report
# ---------------------------------------------------------------------------


def _record(seed, status="complete", steps=100, distance=10.0, coverage=0.99, **kwargs):
    fields = {
        "seed": seed,
        "case": f"layout {seed}",
        "status": status,
        "steps": steps,
        "distance": distance,
        "collided": False,
        "least_clearance": 0.2,
        "coverage": coverage,
        "coverage_times": (5.0, 6.0, 7.0),
        "occupied_precision": 1.0,
        "free_precision": 1.0,
        "surface_recall": 0.98,
        "cell_accuracy": 0.99,
        "switches": 1,
        "blacklisted": 0,
        "evaluations": 10,
        "step_ms": (10.0,) * 20,
        "evaluation_step_ms": (20.0,),
        "position_rmse": 0.02,
        "lost": False,
    }
    return ExplorationRecord(**{**fields, **kwargs})


def test_a_summary_counts_completions_with_their_interval_and_the_coverage_tail():
    records = [
        _record(s, coverage=c) for s, c in zip(range(10), np.linspace(0.9, 1.0, 10), strict=True)
    ]
    records[0] = _record(0, status="timeout", coverage=0.5)
    records[1] = _record(1, coverage=0.85)  # complete, below 90 %: premature
    summary = summarize(records)
    assert summary.episodes == 10 and summary.complete == 9 and summary.premature == 1
    low, high = summary.complete_interval
    assert low < 0.9 < high
    assert summary.coverage_min == 0.5 and summary.timeouts == 1
    assert summary.step_p99_ms == pytest.approx(10.0) and summary.worst_step_ms == 10.0


def test_a_summary_keeps_the_squeezes_clearance_apart():
    records = [
        _record(0, least_clearance=0.18),
        _record(1, least_clearance=0.17, squeezed_steps=9, squeezed_clearance=0.12),
        _record(2, least_clearance=0.19, squeezed_steps=4, squeezed_clearance=0.13),
    ]
    summary = summarize(records)
    assert summary.least_clearance == 0.17 and summary.squeezed_clearance == 0.12
    assert summary.squeezed == 2
    assert summarize(records[:1]).squeezed == 0
    assert math.isnan(summarize(records[:1]).squeezed_clearance)
    text = render_report([Row("E-slam", tuple(records))], title="Exploration", header=[])
    assert "| 0.170 | 2 | 0.120 |" in text


def test_records_written_before_the_squeeze_still_load(tmp_path):
    path = tmp_path / "old.json"
    save_records(path, [Row("E-slam", (_record(0),))], [])
    data = json.loads(path.read_text())
    for name in ("squeezed_steps", "squeezed_clearance"):
        del data["rows"][0]["episodes"][0][name]
    path.write_text(json.dumps(data))
    ((row,), _) = load_records(path)
    assert row.episodes[0].squeezed_steps == 0 and row.episodes[0].least_clearance == 0.2


def test_records_written_before_the_split_still_load_without_one(tmp_path):
    assert math.isnan(_record(0).never_seen) and math.isnan(_record(0).seen_not_free), (
        "a record built without the split has none: NaN, not a zero that reads as all seen"
    )
    path = tmp_path / "old.json"
    save_records(path, [Row("E-slam", (_record(0, never_seen=0.004, seen_not_free=0.006),))], [])
    data = json.loads(path.read_text())
    for name in ("never_seen", "seen_not_free"):
        del data["rows"][0]["episodes"][0][name]
    path.write_text(json.dumps(data))
    ((row,), _) = load_records(path)
    episode = row.episodes[0]
    assert math.isnan(episode.never_seen) and math.isnan(episode.seen_not_free), (
        "an old record loads with the split unknown"
    )
    assert episode.coverage == 0.99, "and its coverage as it was"


def test_a_summary_and_the_report_show_the_split():
    records = [
        _record(0, never_seen=0.002, seen_not_free=0.001),
        _record(1, never_seen=0.004, seen_not_free=0.003),
    ]
    summary = summarize(records)
    assert summary.never_seen_mean == pytest.approx(0.003), "the mean of 0.002 and 0.004"
    assert summary.seen_not_free_mean == pytest.approx(0.002), "the mean of 0.001 and 0.003"
    assert math.isnan(summarize([_record(0)]).never_seen_mean), "no split recorded: none shown"
    mixed = summarize([_record(0, never_seen=0.002, seen_not_free=0.001), _record(1)])
    assert math.isnan(mixed.never_seen_mean) and math.isnan(mixed.seen_not_free_mean), (
        "a row mixing old and new records averages over none of it, not over the new part"
    )
    text = render_report([Row("E-slam", tuple(records))], title="Exploration", header=[])
    assert "| Uncovered never seen / seen not free mean |" in text, text
    assert "| 0.0030 / 0.0020 |" in text, "the row shows both means"


def test_a_summary_skips_an_episode_without_step_times(recwarn):
    summary = summarize([_record(0), _record(1, step_ms=())])
    assert summary.step_p99_ms == pytest.approx(10.0)
    assert not [w for w in recwarn if issubclass(w.category, RuntimeWarning)]


def test_a_pairing_takes_median_ratios_on_layouts_both_complete_and_mcnemar():
    first = [_record(0, steps=110, distance=11.0), _record(1, steps=90), _record(2, "timeout")]
    second = [_record(0), _record(1), _record(2)]
    paired = pair(first, second)
    assert paired.both == 2
    assert paired.time_ratio == pytest.approx(np.median([1.1, 0.9]))
    assert paired.distance_ratio == pytest.approx(np.median([1.1, 1.0]))
    assert (paired.first_only, paired.second_only) == (0, 1)
    assert paired.mcnemar_p == 1.0
    with pytest.raises(ValueError, match="same seeds"):
        pair(first, second[:2])


def test_the_sign_test_asks_whether_the_first_row_is_the_slower():
    slower = pair([_record(s, steps=120) for s in range(3)], [_record(s) for s in range(3)])
    assert (slower.first_faster, slower.second_faster) == (0, 3)
    assert slower.faster_p == pytest.approx(0.125)
    faster = pair([_record(s, steps=80) for s in range(3)], [_record(s) for s in range(3)])
    assert faster.faster_p == 1.0


def test_records_round_trip_and_merge_one_runs_jobs_only(tmp_path):
    rows = [Row("E-slam", tuple(_record(s) for s in range(2)))]
    header = [("Seeds", "0 to 1"), ("Commit", "abc")]
    save_records(tmp_path / "a.json", rows, header)
    assert load_records(tmp_path / "a.json") == (rows, header)
    save_records(tmp_path / "b.json", [Row("E-oracle", rows[0].episodes)], header)
    merged, merged_header = merge_records([tmp_path / "a.json", tmp_path / "b.json"])
    assert [r.name for r in merged] == ["E-slam", "E-oracle"] and merged_header == header
    with pytest.raises(ValueError, match="twice"):
        merge_records([tmp_path / "a.json", tmp_path / "a.json"])
    save_records(tmp_path / "c.json", [Row("E-truepose", (_record(5),))], header)
    with pytest.raises(ValueError, match="different seeds"):
        merge_records([tmp_path / "a.json", tmp_path / "c.json"])


def test_the_report_has_every_row_and_pairs_slam_with_both_references():
    episodes = tuple(_record(s) for s in range(3))
    rows = [Row(name, episodes) for name in ("E-slam", "E-truepose", "E-oracle")]
    text = render_report(rows, title="Exploration", header=[("Seeds", "0 to 2")])
    for name in ("E-slam", "E-truepose", "E-oracle"):
        assert f"| {name} |" in text
    assert "E-slam against E-truepose" in text and "E-slam against E-oracle" in text
    assert "not an optimal tour" in text
    assert "E-oracle runs without the last resort" in text


def test_a_report_of_rows_the_harness_does_not_define_has_no_word_on_its_references():
    rows = [Row("E-virtual", tuple(_record(s) for s in range(2)))]
    text = render_report(rows, title="Exploration", header=[("Seeds", "0 to 1")])
    assert "| E-virtual |" in text
    assert "Rows:" not in text and "not an optimal tour" not in text, text


def test_the_robot_is_the_navigation_environments_robot():
    """The rows drive the environment's robot: one place for its limits and control period."""
    defaults = inspect.signature(NavigationGymEnv).parameters
    env = (defaults["v_max"].default, defaults["omega_max"].default, defaults["dt"].default)
    assert env == (rows_module.V_MAX, rows_module.OMEGA_MAX, rows_module.DT)
    assert records_module.DT is rows_module.DT, "one DT"


def test_every_row_is_named_and_described():
    assert set(ROWS) == {"E-slam", "E-truepose", "E-oracle", "E-big", "E-edge"}
    assert {r.source for r in ROWS.values()} == {"slam", "truepose", "oracle"}
    assert all(r.robot_radius == NavigatorParams().robot_radius for r in ROWS.values())
