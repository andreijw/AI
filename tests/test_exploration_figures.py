"""scripts/exploration_figures.py: the data behind the exploration figures in
docs/learn/navigation/exploration.md.

Each test pins a claim a caption or the page makes, so the picture and the page cannot drift apart. The
pictures themselves are tested in tests/test_make_doc_media.py.
"""

import json
import math
from pathlib import Path

import numpy as np
import pytest

from rl_navigation.exploration_comparison import ROWS, layout_case, run_episode
from rl_navigation.planning.explorer import ExplorerParams
from rl_navigation.planning.frontiers import FrontierParams
from tests.helpers import load_script, needs_matplotlib, slam_grid_at, spy_grid_reads

exploration_figures = load_script("exploration_figures")

SEED = 12000  # a tuning layout (12000 to 12199), as in scripts/doc_media.json
MANIFEST = Path(__file__).resolve().parents[1] / "scripts" / "doc_media.json"


@pytest.fixture(scope="module")
def frontiers_run():
    return exploration_figures.frontiers_data(SEED)


@pytest.fixture(scope="module")
def coverage_runs():
    return exploration_figures.coverage_data(SEED)


def test_the_recipes_use_tuning_layouts_only_never_a_held_out_one():
    recipes = [
        item["recipe"]
        for item in json.loads(MANIFEST.read_text())["media"]
        if item.get("recipe", {}).get("kind") == "exploration"
    ]
    assert {r["figure"] for r in recipes} == set(exploration_figures.FIGURES)
    assert all(12000 <= r["seed"] <= 12199 for r in recipes), "the judged layouts are 80000 up"


def test_the_snapshot_lists_the_reachable_clusters_best_score_first_with_the_documented_score(
    frontiers_run,
):
    snap = frontiers_run.snapshot
    assert snap is not None and snap.step == exploration_figures.SNAPSHOT_STEP
    assert len(snap.frontiers) >= 3, (
        "a few clusters to choose between, or the figure teaches nothing"
    )
    weight = FrontierParams().distance_weight
    scores = [f.score for f in snap.frontiers]
    assert scores == sorted(scores, reverse=True)
    for f in snap.frontiers:
        assert f.score == pytest.approx(f.gain * math.exp(-weight * f.distance))


def test_a_frontier_cell_is_known_free_beside_unknown_and_a_dropped_one_is_no_cluster(
    frontiers_run,
):
    snap = frontiers_run.snapshot
    free = snap.observed & (snap.log_odds < 0.0)
    unknown = ~snap.observed
    padded = np.pad(unknown, 1)
    beside_unknown = padded[:-2, 1:-1] | padded[2:, 1:-1] | padded[1:-1, :-2] | padded[1:-1, 2:]
    kept = np.zeros_like(snap.dropped)
    for f in snap.frontiers:
        kept[f.cells[:, 0], f.cells[:, 1]] = True
    assert snap.dropped.any(), "the figure shows what the filters drop"
    assert not (kept & snap.dropped).any()
    assert (free & beside_unknown)[kept].all(), (
        "kept cells are known free with an unknown edge neighbour"
    )


def test_the_chosen_target_is_a_cluster_the_explorer_kept_and_the_robot_is_on_the_path(
    frontiers_run,
):
    snap = frontiers_run.snapshot
    assert snap.target is not None
    nearest = min(math.dist(snap.target, f.point) for f in snap.frontiers)
    assert nearest <= 0.5, "within the explorer's match radius of a cluster found now"
    assert math.dist(snap.path[0], frontiers_run.start[:2]) == 0.0
    assert len(snap.path) == snap.step + 1
    assert math.dist(snap.path[-1], snap.pose[:2]) < 0.1, "SLAM's pose is near the true one"


def test_the_finished_exploration_is_complete_with_a_map_covering_the_region(frontiers_run):
    run = frontiers_run
    assert run.status == "complete"
    assert len(run.path) == run.steps + 1 and len(run.coverage) == run.steps
    assert run.scores["coverage"] == pytest.approx(run.coverage[-1])
    assert run.scores["coverage"] > 0.9, "a complete run below 90 % would be a premature stop"
    cells = np.floor(run.path / run.resolution).astype(int)
    assert not run.arena_map[cells[:, 1], cells[:, 0]].any(), "the path stays out of obstacles"


@pytest.mark.parametrize("name", ["E-slam", "E-truepose"])
def test_the_figures_play_an_episode_as_the_evaluation_does(coverage_runs, name):
    """The same streams and the same loop as ``run_episode``, so the figure shows what the tables score."""
    run = {r.row: r for r in coverage_runs}[name]
    record = run_episode(ROWS[name], layout_case(SEED), SEED)
    assert (run.status, run.steps) == (record.status, record.steps)
    assert run.scores["coverage"] == pytest.approx(record.coverage)
    assert run.scores["occupied_precision"] == pytest.approx(record.occupied_precision)


def test_both_rows_cover_the_region_on_the_same_layout(coverage_runs):
    slam, truepose = coverage_runs
    assert (slam.row, truepose.row) == ("E-slam", "E-truepose")
    assert np.array_equal(slam.arena_map, truepose.arena_map)
    assert slam.start == truepose.start
    for run in coverage_runs:
        assert run.coverage[-1] > 0.95


def test_a_finer_slam_grid_is_drawn_and_scored_on_the_5cm_region(monkeypatch):
    """With SLAM's grid at 2.5 cm, the region and the true map stay at the scoring resolution,
    and the map kept is the grid's own (twice as many cells a side)."""
    from functools import partial

    from rl_navigation.mapping.evaluation import SCORE_RESOLUTION

    slam_grid_at(monkeypatch, 0.025, 1)
    monkeypatch.setattr(exploration_figures, "ExplorerParams", partial(ExplorerParams, max_steps=3))
    reads = spy_grid_reads(monkeypatch)
    run = exploration_figures.map_data(SEED)
    assert reads == [0.025] * (run.steps + 1), "each step's coverage and the map kept"
    assert run.resolution == SCORE_RESOLUTION
    assert run.region.shape == run.arena_map.shape
    assert run.log_odds.shape == tuple(2 * n for n in run.region.shape)
    assert 0.0 < run.scores["coverage"] < 1.0


def test_the_frontier_snapshot_keeps_the_planners_cell_it_is_drawn_at(monkeypatch):
    """With SLAM's grid at 2.5 cm the snapshot is the planner's 5 cm view, drawn at its own
    cell (``world_map.resolution``), not the map's."""
    from functools import partial

    slam_grid_at(monkeypatch, 0.025, 1)
    steps = exploration_figures.SNAPSHOT_STEP + 5
    monkeypatch.setattr(
        exploration_figures, "ExplorerParams", partial(ExplorerParams, max_steps=steps)
    )
    run = exploration_figures.frontiers_data(SEED)
    assert run.snapshot is not None and run.snapshot.resolution == 0.05
    assert run.snapshot.log_odds.shape == run.region.shape
    assert run.log_odds.shape == tuple(2 * n for n in run.region.shape)


@needs_matplotlib
def test_every_figure_draws_to_an_rgb_image():
    for figure in exploration_figures.FIGURES:
        image = exploration_figures.render(figure, SEED)
        assert image.mode == "RGB" and image.width > 500 and image.height > 300


def test_the_target_stays_on_a_cluster_that_scores_less_than_the_best_but_within_the_hysteresis(
    frontiers_run,
):
    """The page's picture: the star is on cluster 2 because cluster 1 does not beat it by 1.25 times."""
    snap = frontiers_run.snapshot
    ranked = sorted(range(len(snap.frontiers)), key=lambda k: -snap.frontiers[k].score)
    assert ranked == list(range(len(snap.frontiers))), "numbered by score, best first"
    on = min(ranked, key=lambda k: math.dist(snap.target, snap.frontiers[k].point))
    assert on == 1, "the star is on cluster 2, as the page says"
    best, kept = snap.frontiers[0].score, snap.frontiers[1].score
    assert kept < best <= (1.0 + ExplorerParams().hysteresis) * kept
