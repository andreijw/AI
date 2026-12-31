"""Seeded mapping runs on the simulator's true trajectory, scored against the true map.

A desk tool, not part of the library a robot imports (``rl_navigation.mapping`` does not import it).
The runs are :func:`~rl_navigation.estimation.runs.record_run`'s (re-exported here, where it was
first written, with :class:`~rl_navigation.estimation.runs.MappingRun`): ``run_trial``'s wandering
robot with no filter in the loop. :func:`build_map` maps the run's scans from its true poses (or, as
a control, from dead reckoning on the same encoders), and :func:`score_map` compares the map with
the arena rasterised by :func:`~rl_navigation.sim.geometry.occupancy_grid`.

Imports NumPy, ``rl_navigation.sim``, ``rl_navigation.estimation`` (``runs`` for the recorded
runs, ``averages``) and the mapping core.
"""

from collections.abc import Sequence
from typing import Literal, NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

from rl_navigation.estimation.averages import mean_or_nan
from rl_navigation.estimation.runs import MappingRun, record_run
from rl_navigation.mapping.beams import sensor_rays
from rl_navigation.mapping.grid import LogOddsModel, OccupancyGrid
from rl_navigation.sim.geometry import Arena, cast_rays, occupancy_grid
from rl_navigation.sim.layouts import LayoutParams
from rl_navigation.sim.sensors import RangeSensor

PoseSource = Literal["true", "dead_reckoning"]
BoolGrid = NDArray[np.bool_]
#: The cell side, in metres, of the true maps and regions the explorer's maps are scored on, and of
#: ``SLAM-4``'s rebuilt map: the resolution their gates were registered at. A finer map is scored
#: by area on these cells (:func:`score_cells`).
SCORE_RESOLUTION = 0.05


def map_from_poses(
    arena: Arena,
    sensor: RangeSensor,
    poses: ArrayLike,
    readings: ArrayLike,
    model: LogOddsModel,
    *,
    resolution: float = 0.05,
) -> OccupancyGrid:
    """Scans mapped at the given poses on the arena's frame (origin ``(0, 0)``,
    ``occupancy_grid``'s shape), so :func:`score_map` can score the result.

    Args:
        arena: The true arena, for the frame.
        sensor: The sensor that read the scans.
        poses: ``(T, 3)`` the pose of each scan: the truth, dead reckoning, or an estimate
            aligned to the truth.
        readings: ``(T, N)`` the scans.
        model: The log-odds model.
        resolution: Cell side in metres.

    Raises:
        ValueError: Not one pose per scan.
    """
    poses = np.asarray(poses, dtype=np.float64).reshape(-1, 3)
    scans = np.asarray(readings, dtype=np.float64)
    if len(poses) != len(scans):
        raise ValueError(
            f"map_from_poses needs one pose per scan, got {len(poses)} poses and {len(scans)} "
            "scans."
        )
    rows, cols = occupancy_grid(arena, resolution).shape
    grid = OccupancyGrid(sensor, (rows, cols), resolution, model)
    for pose, scan in zip(poses, scans, strict=True):
        grid.update(pose, scan)
    return grid


def build_map(
    run: MappingRun,
    model: LogOddsModel,
    *,
    resolution: float = 0.05,
    poses: PoseSource = "true",
) -> OccupancyGrid:
    """The run's scans mapped on the arena's frame, from the true poses or from dead reckoning
    (:func:`map_from_poses` takes any other trajectory).

    Args:
        run: The run.
        model: The log-odds model.
        resolution: Cell side in metres.
        poses: ``"true"`` for the simulator's poses (mapping with known poses), or
            ``"dead_reckoning"`` for the encoders' own estimate (the control that shows why the
            pose must be estimated with the map).

    Raises:
        ValueError: An unknown ``poses``.
    """
    sources = {"true": run.true_poses, "dead_reckoning": run.dead_reckoning}
    if poses not in sources:
        raise ValueError(f"build_map poses must be one of {sorted(sources)}, got {poses!r}.")
    return map_from_poses(
        run.arena, run.sensor, sources[poses], run.readings, model, resolution=resolution
    )


def dilate(mask: BoolGrid, outside: bool = False, *, cells: int = 1) -> BoolGrid:
    """``mask`` grown by ``cells`` cells in all 8 directions (to the square of side
    ``2 cells + 1`` around each cell); cells beyond the edge count as ``outside``."""
    padded = np.pad(mask, cells, constant_values=outside)
    rows, cols = mask.shape
    width = 2 * cells + 1
    across = np.zeros((rows + 2 * cells, cols), dtype=bool)
    for dj in range(width):
        across |= padded[:, dj : dj + cols]
    grown = np.zeros_like(mask)
    for di in range(width):
        grown |= across[di : di + rows]
    return grown


def subdivision(map_shape: tuple[int, ...], frame_shape: tuple[int, ...]) -> int:
    """``k``, when a map of ``map_shape`` cells splits each of a frame's ``frame_shape`` cells
    (a true map's or a region's) into ``k x k``: 1 for a map on the frame's own cells.

    Raises:
        ValueError: Shapes that do not nest: no whole ``k`` of at least 1, the same on both axes.
    """
    rows, cols = frame_shape
    k = map_shape[0] // rows if rows else 0
    if k < 1 or tuple(map_shape) != (k * rows, k * cols):
        raise ValueError(
            f"a map of {tuple(map_shape)} cells does not nest in a frame of "
            f"{tuple(frame_shape)} cells: it needs the same whole number of cells, at least 1, "
            "across each frame cell on both axes."
        )
    return k


def refine(mask: BoolGrid, k: int) -> BoolGrid:
    """Each cell of ``mask`` given to the ``k x k`` cells that split it."""
    refined: BoolGrid = mask.repeat(k, axis=0).repeat(k, axis=1)
    return refined


class TrueMaps(NamedTuple):
    """The arena rasterised for scoring, each ``(rows, cols)`` on ``occupancy_grid``'s frame.

    Attributes:
        touching: Cells within half a cell of an obstacle (``inflate = resolution / 2``),
            boundary walls included: what a map should call occupied.
        inside: Cells whose centre is inside an obstacle (``inflate = 0``).
        surface: ``touching`` cells next to one that is not: the surfaces a sensor can see.
        band: Cells within one cell of the border between ``touching`` and the rest, where a map
            may call a cell either way.
        deep: ``inside`` cells whose 8 neighbours are all ``inside``, a neighbour beyond the
            grid's edge counting as not: more than a cell inside an obstacle, where free is wrong.
    """

    touching: BoolGrid
    inside: BoolGrid
    surface: BoolGrid
    band: BoolGrid
    deep: BoolGrid


def true_maps(arena: Arena, resolution: float) -> TrueMaps:
    """The arena's true maps for scoring, from :func:`occupancy_grid`."""
    touching = occupancy_grid(arena, resolution, inflate=resolution / 2.0)
    inside = occupancy_grid(arena, resolution)
    surface = touching & dilate(~touching)
    band = surface | (~touching & dilate(touching))
    deep = inside & ~dilate(~inside, outside=True)
    return TrueMaps(touching, inside, surface, band, deep)


def visible_cells(
    arena: Arena, sensor: RangeSensor, poses: ArrayLike, shape: tuple[int, int], resolution: float
) -> BoolGrid:
    """Cells holding the noise-free end point of some ray, within ``max_range``, at some pose.

    Each of a cone's rays counts on its own, so these are the surfaces the sensor's rays reach.
    An end point at or below ``min_range`` counts as visible too, although such a reading carries
    no range and maps nothing: it is not filtered out, so that ``MAP-1``'s published
    ``visible_surface_recall`` keeps the definition it was judged with. They are rare: on
    ``MAP-1``'s runs (seeds 101 to 150) no lidar ray ended that close, and 15 of 750,000 HC-SR04
    rays did (sonars on the robot's edge passing within 1.2 cm of a surface).
    """
    origins, angles = sensor_rays(sensor, np.asarray(poses, dtype=np.float64).reshape(-1, 3))
    ranges = cast_rays(arena, origins, angles[:, None])[:, 0]
    reached = ranges < sensor.max_range
    ends = origins[reached] + ranges[reached, None] * np.column_stack(
        [np.cos(angles[reached]), np.sin(angles[reached])]
    )
    rows = np.clip(np.floor(ends[:, 1] / resolution).astype(np.intp), 0, shape[0] - 1)
    cols = np.clip(np.floor(ends[:, 0] / resolution).astype(np.intp), 0, shape[1] - 1)
    visible = np.zeros(shape, dtype=bool)
    visible[rows, cols] = True
    return visible


def score_map(grid: OccupancyGrid, arena: Arena, poses: ArrayLike) -> dict[str, float]:
    """A map against the arena's true maps (:func:`true_maps`).

    Args:
        grid: The map, on the arena's frame (origin ``(0, 0)``, ``occupancy_grid``'s shape).
        arena: The true arena.
        poses: ``(T, 3)`` the true poses the scans were read at (for the visible surfaces).

    Returns:
        - ``observed_free_share``: the share of free cells (not ``touching``) ever updated;
        - ``cell_accuracy``: over observed cells off the ``band``, the share whose label
          (occupied when ``l > 0``) matches ``touching``;
        - ``occupied_precision``: the share of occupied cells within one cell of ``touching``
          (NaN when none is occupied);
        - ``visible_surface_recall``: the share of ``surface`` cells within one cell of a visible
          one that have an occupied cell within one cell;
        - ``surface_recall``: the same over every ``surface`` cell, seen or not;
        - ``false_free_cells``: the number of ``deep`` cells mapped free (``l < 0``).

    Raises:
        ValueError: A grid not on the arena's frame.
    """
    truth = true_maps(arena, grid.resolution)
    if grid.origin != (0.0, 0.0) or grid.shape != truth.touching.shape:
        raise ValueError(
            f"score_map needs a grid on the arena's frame: origin (0, 0) and shape "
            f"{truth.touching.shape}, got {grid.origin} and {grid.shape}."
        )
    cells = score_cells(grid.log_odds, grid.observed, truth)
    visible = visible_cells(arena, grid.sensor, poses, grid.shape, grid.resolution)
    seen_surface = truth.surface & dilate(visible)
    return {
        "observed_free_share": cells["observed_free_share"],
        "cell_accuracy": cells["cell_accuracy"],
        "occupied_precision": cells["occupied_precision"],
        "visible_surface_recall": mean_or_nan(dilate(grid.occupied())[seen_surface]),
        "surface_recall": cells["surface_recall"],
        "false_free_cells": cells["false_free_cells"],
    }


def score_cells(log_odds: ArrayLike, observed: ArrayLike, truth: TrueMaps) -> dict[str, float]:
    """:func:`score_map`'s figures that need no poses, from a map's log-odds and observed cells
    on the frame of ``truth`` (occupied where ``l > 0``, free where ``l < 0``):
    ``observed_free_share``, ``cell_accuracy``, ``occupied_precision``, ``surface_recall`` and
    ``false_free_cells``.

    **A finer map**, whose cells split each of ``truth``'s into ``k x k`` (:func:`subdivision`),
    is scored by area on ``truth``'s cells: each true label, its one-cell dilations included, is
    given to the ``k x k`` map cells of its cell (:func:`refine`), every share is taken over the
    map's cells, the map's own "within one cell" reaches ``k`` of its cells, and
    ``false_free_cells`` counts ``truth``'s cells (``k^2`` map cells each). A map split ``k x k``
    from one on ``truth``'s cells scores exactly as that map does.

    Raises:
        ValueError: A map whose cells do not nest in ``truth``'s.
    """
    logs = np.asarray(log_odds, dtype=np.float64)
    seen = np.asarray(observed, dtype=bool)
    k = subdivision(logs.shape, truth.touching.shape)
    occupied = logs > 0.0
    touching = refine(truth.touching, k)
    judged = seen & ~refine(truth.band, k)
    return {
        "observed_free_share": mean_or_nan(seen[~touching]),
        "cell_accuracy": mean_or_nan((occupied == touching)[judged]),
        "occupied_precision": mean_or_nan(refine(dilate(truth.touching), k)[occupied]),
        "surface_recall": mean_or_nan(dilate(occupied, cells=k)[refine(truth.surface, k)]),
        "false_free_cells": float(((logs < 0.0) & refine(truth.deep, k)).sum()) / k**2,
    }


def map_trial(
    seed: int,
    sensor: RangeSensor,
    model: LogOddsModel,
    *,
    steps: int = 600,
    dropout_prob: float | None = None,
    resolution: float = 0.05,
    poses: PoseSource = "true",
    layout_params: LayoutParams | None = None,
) -> dict[str, float]:
    """Record a run, map it and score it: :func:`score_map`'s figures plus ``steps`` (the run's
    length) and ``collided`` (1.0 for a run that ended at a collision, whose partial map is scored
    all the same)."""
    run = record_run(
        seed, sensor, steps=steps, dropout_prob=dropout_prob, layout_params=layout_params
    )
    grid = build_map(run, model, resolution=resolution, poses=poses)
    return {
        **score_map(grid, run.arena, run.true_poses),
        "steps": float(len(run.true_poses)),
        "collided": float(run.collided),
    }


def summarize_maps(scores: Sequence[dict[str, float]]) -> dict[str, float]:
    """Each figure's mean, minimum and sample standard deviation over runs, NaN runs skipped.

    Returns:
        ``<name>_mean``, ``<name>_min`` and ``<name>_sd`` for every figure but ``collided``
        (NaN when no run has a value; the deviation also with a single one);
        ``false_free_cells_max``; ``runs``; and ``collisions``.

    Raises:
        ValueError: No runs.
    """
    if not scores:
        raise ValueError("summarize_maps needs runs; got no runs.")
    summary: dict[str, float] = {}
    for name in scores[0]:
        if name == "collided":
            continue
        values = np.array([run[name] for run in scores], dtype=np.float64)
        values = values[~np.isnan(values)]
        # Not mean_or_nan: the three lines keep one guard, parallel with _min and _sd.
        summary[f"{name}_mean"] = float(values.mean()) if len(values) else float("nan")
        summary[f"{name}_min"] = float(values.min()) if len(values) else float("nan")
        summary[f"{name}_sd"] = float(values.std(ddof=1)) if len(values) > 1 else float("nan")
    if "false_free_cells" in scores[0]:
        summary["false_free_cells_max"] = float(max(run["false_free_cells"] for run in scores))
    summary["runs"] = float(len(scores))
    summary["collisions"] = float(sum(run.get("collided", 0.0) for run in scores))
    return summary
