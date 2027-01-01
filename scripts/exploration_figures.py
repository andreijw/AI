"""The exploration figures of ``docs/learn/navigation/exploration.md``, drawn from the real code.

``make_doc_media.py`` makes them from an ``exploration`` recipe and loads this file only then. Each
figure is a data function (the library and the simulator, no matplotlib) and a drawing function;
:func:`render` turns one into an RGB image. ``tests/test_exploration_figures.py`` pins the claim each
caption makes against the data.

- ``frontiers``: the SLAM explorer's own map a few seconds in: known free, occupied and unknown cells,
  the frontier cells it keeps coloured by cluster (best score first), the ones it drops in grey,
  the chosen target and the path so far.
- ``map``: the finished exploration, the true arena with the path beside the map the robot built.
- ``coverage``: the same layout explored on SLAM and on the true pose (rows ``E-slam`` and
  ``E-truepose``): the share of the region known free over time, and the two paths.

The recipe's ``seed`` is the layout's and the episode's, as in ``compare_explorer.py``; use a tuning
layout (12000 to 12199), never a held-out one. Nothing here draws random numbers beyond the
evaluation's own named streams. Plain classes and NamedTuples only: the file is loaded by path without
registering in ``sys.modules``.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from rl_navigation.autonomy import SlamExplorer
from rl_navigation.exploration_comparison import (
    ROWS,
    coverage,
    coverage_region,
    layout_case,
    map_scores,
)
from rl_navigation.exploration_comparison.records import DT
from rl_navigation.exploration_comparison.rows import FOLLOWER, NAVIGATOR, make_runner
from rl_navigation.mapping.evaluation import SCORE_RESOLUTION, true_maps
from rl_navigation.planning.explorer import EXPLORING, STARTING, ExplorerParams
from rl_navigation.planning.frontiers import (
    Frontier,
    FrontierParams,
    find_frontiers,
    frontier_mask,
    map_masks,
    view_gap_pockets,
)
from rl_navigation.sim.odometry import WheelOdometry
from rl_navigation.sim.sensors import ROBOT_LIDAR_BEAMS, lidar
from rl_navigation.sim.streams import episode_rngs
from rl_navigation.sim.world import World

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

FIGURES = ("frontiers", "map", "coverage")
# The control step the ``frontiers`` figure stops at, 4.1 s in: on layout 12000 with the 2.5 cm map,
# a search where the star stays on cluster 2, which cluster 1 outscores by less than the
# hysteresis (the page's picture; step 40 showed it on the 5 cm map).
SNAPSHOT_STEP = 41
COVERAGE_LEVELS = (0.90, 0.95, 0.99)
BoolGrid = NDArray[np.bool_]
FloatGrid = NDArray[np.float64]


def _load_style() -> Any:
    path = Path(__file__).resolve().parent / "figure_style.py"
    spec = importlib.util.spec_from_file_location("figure_style", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


STYLE = _load_style()
# One colour per cluster: the first three categorical slots, then three more that stay apart from them.
CLUSTER_COLOURS = (STYLE.BLUE, STYLE.ORANGE, STYLE.AQUA, "#8e5ac8", "#d4a017", "#c0397a")


# --- data ----------------------------------------------------------------------------------------


class Snapshot(NamedTuple):
    """The SLAM explorer's map at one step as the planner reads it (``window_state``), and what
    the frontier search made of it."""

    step: int
    resolution: float  # the planner's cell, which the view and the frontier cells are in
    log_odds: FloatGrid
    observed: BoolGrid
    frontiers: list[Frontier]  # reachable clusters, best score first
    dropped: BoolGrid  # frontier cells (before the view-gap filter's clusters) that make no target
    pose: FloatGrid  # (3,) the estimate
    target: FloatGrid | None  # (2,) the explorer's chosen target, a cell centre
    path: FloatGrid  # (K, 2) the true path so far


class Exploration(NamedTuple):
    """One row's finished exploration of one layout."""

    row: str
    seed: int
    resolution: float  # the cell side of the true map and the region (SCORE_RESOLUTION)
    arena_map: BoolGrid  # (rows, cols) true obstacle cells
    region: BoolGrid  # the cells the explorer should see
    start: tuple[float, float, float]
    status: str
    steps: int
    path: FloatGrid  # (steps + 1, 2) the true path, start first
    coverage: FloatGrid  # (steps,) the region known free after each step
    log_odds: FloatGrid  # the map built, in its own cells (``grid_window_state``)
    observed: BoolGrid
    scores: dict[str, float]
    snapshot: Snapshot | None


def _play(row_name: str, seed: int, snapshot_step: int | None) -> Exploration:
    """``row_name``'s robot on layout ``seed`` until the explorer stops, as ``run_episode`` plays it
    (the same streams), keeping the paths, the coverage and, for ``E-slam``, the map at
    ``snapshot_step`` with its frontiers."""
    row, case = ROWS[row_name], layout_case(seed)
    world_rng, encoder_rng = episode_rngs(seed)
    sensor = lidar(num_beams=ROBOT_LIDAR_BEAMS, dropout_prob=case.dropout_prob)
    world = World(case.arena, sensor, case.start, case.start[:2], dt=DT)
    odometry = WheelOdometry()
    params = ExplorerParams()
    resolution = SCORE_RESOLUTION
    slam = None
    if row.source == "slam":
        size = (case.arena.width, case.arena.height)
        slam = SlamExplorer.build(
            sensor, odometry, world.pose, NAVIGATOR, FOLLOWER, size, explorer=params
        )
        runner = None
    else:
        runner = make_runner(row, world, sensor, odometry, params)
    region = coverage_region(case.arena, resolution, row.robot_radius, case.start)
    path = [world.pose[:2].copy()]
    covered: list[float] = []
    snapshot = None
    travel = np.zeros(2)
    steps = 0
    while True:
        readings, ranges = world.read_sensors(world_rng)
        if slam is not None:
            command = slam.step(travel, readings)
            status = slam.status
            window = slam.loop.world_map.grid_window_state
        else:
            assert runner is not None
            command = runner.step(travel, readings, ranges)
            status = runner.status
            window = runner.window
        if snapshot is None and slam is not None and snapshot_step == steps:
            snapshot = _snapshot(slam, np.array(path), steps)
        if status not in (STARTING, EXPLORING):
            break
        motion = world.step(command.v, command.omega, world_rng)
        steps += 1
        if motion.collided:
            raise RuntimeError(f"layout {seed}: the {row_name} robot collided at step {steps}")
        path.append(world.pose[:2].copy())
        travel = odometry.read(motion.v, motion.omega, DT, encoder_rng)
        covered.append(coverage(*window(), region))
    log_odds, observed = (np.array(a) for a in window())
    return Exploration(
        row=row_name,
        seed=seed,
        resolution=resolution,
        arena_map=true_maps(case.arena, resolution).inside,
        region=region,
        start=case.start,
        status=status,
        steps=steps,
        path=np.array(path),
        coverage=np.array(covered),
        log_odds=log_odds,
        observed=observed,
        scores=map_scores(log_odds, observed, case.arena, region),
        snapshot=snapshot,
    )


def _snapshot(slam: SlamExplorer, path: FloatGrid, step: int) -> Snapshot:
    """The explorer's frontier search on its current map (what its next evaluation would see)."""
    world_map, explorer = slam.loop.world_map, slam.explorer
    params = FrontierParams(robot_radius=NAVIGATOR.robot_radius)
    log_odds, observed = (np.array(a) for a in world_map.window_state())
    pose = slam.loop.pose
    found = find_frontiers(world_map, pose, params, excluded=explorer.blacklist)
    known_free, unknown = map_masks(log_odds, observed)
    pockets = view_gap_pockets(unknown, known_free, params.min_unknown_cells(world_map.resolution))
    cells = frontier_mask(known_free, unknown & ~pockets)
    for frontier in found:
        cells[frontier.cells[:, 0], frontier.cells[:, 1]] = False
    return Snapshot(
        step,
        world_map.resolution,
        log_odds,
        observed,
        found,
        cells,
        pose.copy(),
        explorer.target,
        path,
    )


def frontiers_data(seed: int) -> Exploration:
    """The ``frontiers`` figure's data: ``E-slam`` on layout ``seed``, with a snapshot at
    :data:`SNAPSHOT_STEP`."""
    return _play("E-slam", seed, SNAPSHOT_STEP)


def map_data(seed: int) -> Exploration:
    """The ``map`` figure's data: ``E-slam`` on layout ``seed``."""
    return _play("E-slam", seed, None)


def coverage_data(seed: int) -> tuple[Exploration, Exploration]:
    """The ``coverage`` figure's data: ``E-slam`` and ``E-truepose`` on layout ``seed``."""
    return _play("E-slam", seed, None), _play("E-truepose", seed, None)


# --- drawing -------------------------------------------------------------------------------------


def _extent(run: Exploration) -> tuple[float, float, float, float]:
    """The arena's box: where a map of any cell size on its frame is drawn."""
    height, width = run.arena_map.shape
    return (0.0, width * run.resolution, 0.0, height * run.resolution)


def _centres(cells: NDArray[np.intp], resolution: float) -> FloatGrid:
    """``(K, 2)`` the ``(x, y)`` centres of ``(row, col)`` cells."""
    return (cells[:, ::-1] + 0.5) * resolution


def _axes(ax: Axes, run: Exploration, title: str) -> None:
    height, width = run.arena_map.shape
    ax.set_xlim(0.0, width * run.resolution)
    ax.set_ylim(0.0, height * run.resolution)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    STYLE.style(ax, title)
    ax.grid(False)  # a grid would draw lines through the cells


def _draw_map(ax: Axes, log_odds: FloatGrid, observed: BoolGrid, run: Exploration) -> None:
    """Unknown light grey, known free white, occupied ink."""
    from matplotlib.colors import ListedColormap

    state = np.zeros(log_odds.shape)
    state[observed & (log_odds < 0.0)] = 1.0
    state[observed & (log_odds > 0.0)] = 2.0
    ax.imshow(
        state,
        origin="lower",
        extent=_extent(run),
        cmap=ListedColormap([STYLE.GRID, "#ffffff", STYLE.INK]),
        vmin=0.0,
        vmax=2.0,
        interpolation="nearest",
    )


def _draw_frontiers(fig: Figure, run: Exploration) -> None:
    snap = run.snapshot
    assert snap is not None
    ax = fig.subplots(1, 1)
    _draw_map(ax, snap.log_odds, snap.observed, run)
    if snap.dropped.any():
        dropped = _centres(np.argwhere(snap.dropped), snap.resolution)
        ax.scatter(
            *dropped.T,
            marker="s",
            s=9,
            color=STYLE.MUTED,
            linewidths=0,
            label="frontier cells dropped (too short or unreachable)",
        )
    ax.plot(*snap.path.T, color=STYLE.MUTED, linewidth=1.2, label="path so far")
    for k, frontier in enumerate(snap.frontiers):
        colour = CLUSTER_COLOURS[k % len(CLUSTER_COLOURS)]
        points = _centres(frontier.cells, snap.resolution)
        label = (
            f"cluster {k + 1}: gain {frontier.gain:.2f} m², "
            f"{frontier.distance:.1f} m away, score {frontier.score:.2f}"
        )
        ax.scatter(*points.T, marker="s", s=14, color=colour, linewidths=0, label=label)
        ax.plot(*frontier.point, "o", color=colour, markersize=5, markeredgecolor=STYLE.INK)
    if snap.target is not None:
        ax.plot(
            *snap.target,
            "*",
            color="#ffffff",
            markeredgecolor=STYLE.INK,
            markersize=15,
            label="chosen target",
        )
    ax.plot(
        snap.pose[0], snap.pose[1], "^", color=STYLE.INK, markersize=8, label="robot (SLAM pose)"
    )
    ax.set_ylabel("y (m)")
    _axes(
        ax, run, f"The SLAM map {snap.step * DT:.0f} s in: grey unknown, white free, black occupied"
    )
    STYLE.legend(ax, loc="upper left", bbox_to_anchor=(1.01, 1.0))


def _draw_final(fig: Figure, run: Exploration) -> None:
    truth, built = fig.subplots(1, 2, sharey=True)
    height, width = run.arena_map.shape
    for ax in (truth, built):
        ax.plot(*run.path.T, color=STYLE.ORANGE, linewidth=1.2, label="true path")
        ax.plot(*run.path[0], "o", color=STYLE.ORANGE, markeredgecolor=STYLE.INK, markersize=6)
        ax.plot(*run.path[-1], "s", color=STYLE.ORANGE, markeredgecolor=STYLE.INK, markersize=6)
    ax = truth
    ax.imshow(
        run.arena_map,
        origin="lower",
        extent=_extent(run),
        cmap="Greys",
        vmin=0.0,
        vmax=1.6,
        interpolation="nearest",
    )
    ax.contour(
        (np.arange(width) + 0.5) * run.resolution,
        (np.arange(height) + 0.5) * run.resolution,
        run.region.astype(float),
        levels=[0.5],
        colors=[STYLE.BLUE],
        linewidths=1.0,
    )
    ax.plot([], [], color=STYLE.BLUE, linewidth=1.0, label="the region to cover")
    ax.set_ylabel("y (m)")
    _axes(ax, run, "The true arena")
    STYLE.legend(ax, loc="upper left", bbox_to_anchor=(0.0, -0.18), ncols=2)
    _draw_map(built, run.log_odds, run.observed, run)
    scores = run.scores
    _axes(
        built,
        run,
        f"The map it built: {run.status} in {run.steps * DT:.0f} s\n"
        f"coverage {scores['coverage']:.3f}, occupied precision "
        f"{scores['occupied_precision']:.3f},\nsurface recall {scores['surface_recall']:.3f}",
    )


def _draw_coverage(fig: Figure, runs: tuple[Exploration, Exploration]) -> None:
    over, paths = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.4, 1]})
    colours = {"E-slam": STYLE.BLUE, "E-truepose": STYLE.ORANGE}
    names = {"E-slam": "on SLAM (E-slam)", "E-truepose": "on the true pose (E-truepose)"}
    for run in runs:
        over.plot(
            (np.arange(run.steps) + 1) * DT,
            run.coverage,
            color=colours[run.row],
            linewidth=1.6,
            label=f"{names[run.row]}: {run.status} at {run.steps * DT:.0f} s",
        )
        paths.plot(*run.path.T, color=colours[run.row], linewidth=1.2)
    for level in COVERAGE_LEVELS:
        over.axhline(level, color=STYLE.LIGHT, linewidth=0.8, linestyle="--")
        over.text(0.5, level + 0.004, f"{level:.0%}", color=STYLE.MUTED, fontsize=7.5)
    over.set_xlabel("time (s)")
    over.set_ylabel("share of the region known free")
    over.set_ylim(0.0, 1.02)
    over.set_xlim(0.0, max(run.steps for run in runs) * DT)
    STYLE.style(over, "Coverage over time")
    STYLE.legend(over, loc="lower right")
    first = runs[0]
    paths.imshow(
        first.arena_map,
        origin="lower",
        extent=(
            0.0,
            first.arena_map.shape[1] * first.resolution,
            0.0,
            first.arena_map.shape[0] * first.resolution,
        ),
        cmap="Greys",
        vmin=0.0,
        vmax=1.6,
        interpolation="nearest",
    )
    paths.set_ylabel("y (m)")
    _axes(paths, first, "The two true paths, same layout")


_FIGURES: dict[
    str, tuple[tuple[float, float], Callable[[int], Any], Callable[[Figure, Any], None]]
] = {
    "frontiers": ((10.0, 4.8), frontiers_data, _draw_frontiers),
    "map": ((10.0, 5.4), map_data, _draw_final),
    "coverage": ((10.0, 4.2), coverage_data, _draw_coverage),
}


def render(figure: str, seed: int) -> Image.Image:
    """Draw ``figure`` (one of :data:`FIGURES`) on layout ``seed`` and return it as an RGB image.

    Raises:
        ImportError: matplotlib is not installed.
    """
    size, data, draw = _FIGURES[figure]
    return STYLE.render(size, lambda fig: draw(fig, data(seed)))
