"""What an exploration episode is scored on, and how a row and a pair of rows are summarised.

**The region** an explorer should see (:func:`coverage_region`): the cells the robot's centre
can reach from the start in the true configuration space (the arena inflated by ``r + res/2``,
:func:`~rl_navigation.planning.base_inflation`, flooded 4-connected from the start's cell), grown
by the same inflation (what lies within the robot's reach of a reachable centre; the offsets of
:func:`~rl_navigation.planning.inflation_offsets` are measured from a cell's square, so the growth
reaches up to about half a cell farther), less the cells within half a cell of an obstacle
(``true_maps``'s ``touching``). A room behind a gap the robot cannot pass is not in it. The region
is the true map's: a passage that the robot's own map draws a cell narrower on each side may close
in its configuration space while the region still counts the space behind it.

**A map's figures** (:func:`map_scores`), on the arena's frame: ``coverage``, the share of the
region known free (observed, ``l < 0``); ``free_precision``, the share of cells mapped free whose
centre is not inside an obstacle; ``surface_recall``, the share of the obstacle surfaces next to
the region with an occupied cell within one cell (the surfaces the robot could have seen);
:func:`~rl_navigation.mapping.evaluation.score_cells`'s ``occupied_precision`` and
``cell_accuracy``; and what coverage misses, split in two shares of the region that add up to
``1 - coverage``: ``never_seen``, the cells never observed (a pocket no ray reached), and
``seen_not_free``, the cells observed but not free (``l >= 0``: in practice mapped occupied, a
wall drawn thicker than it is). Reported only: no gate reads them.

**A finer map.** The region and the true maps are built at
:data:`~rl_navigation.mapping.evaluation.SCORE_RESOLUTION` by every caller. A map whose cells
split each region cell into ``k x k`` (the SLAM grid at ``SCORE_RESOLUTION / k``) is scored by
area, as :func:`~rl_navigation.mapping.evaluation.score_cells` scores it: each label of a region
cell goes to its ``k x k`` map cells, a region cell half mapped free counts half, and the map's
own "within one cell" reaches ``k`` of its cells. A map split ``k x k`` from a map on the region's
cells scores exactly as that map does.

**A row** (:func:`summarize`): completions with their Wilson interval, collisions, the least
clearance outside and inside a squeeze and the episodes that squeezed, coverage's median, 5th
percentile and minimum, the map figures' means and minima, the means of the two uncovered
shares, the medians of distance and time,
timeouts, lost runs, premature stops (complete below 90 % coverage), switches and blacklisted
targets, and the step times (sliding 10-step 99th percentile, worst, and the median of the steps
that ran an evaluation).

**A pair of rows** played on the same seeds (:func:`pair`): the median ratio of the first's
distance and time to the second's on the layouts both completed, the one-sided sign test of which
finished first (:func:`~rl_navigation.estimation.averages.sign_test_p`), and the exact McNemar
test of completion (:func:`~rl_navigation.estimation.averages.mcnemar_p`).
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from rl_navigation.estimation.averages import (
    mcnemar_p,
    mean_or_nan,
    median_or_nan,
    sign_test_p,
    sliding_means,
)
from rl_navigation.exploration_comparison.records import ExplorationRecord
from rl_navigation.mapping.evaluation import (
    dilate,
    refine,
    score_cells,
    subdivision,
    true_maps,
)
from rl_navigation.planning import NavigatorParams, base_inflation, inflation_offsets
from rl_navigation.sim.geometry import Arena, occupancy_grid
from rl_navigation.sim.layouts import flood_distances
from rl_navigation.stats import wilson_interval

BoolGrid = NDArray[np.bool_]
#: Steps per sliding mean of the step times: the navigator's replan period.
PERIOD = NavigatorParams().replan_every


def coverage_region(
    arena: Arena, resolution: float, robot_radius: float, start: ArrayLike
) -> BoolGrid:
    """``(rows, cols)`` the cells the explorer should see (see the module docstring).

    Raises:
        ValueError: A start outside the arena.
    """
    inflation = base_inflation(robot_radius, resolution)
    blocked = occupancy_grid(arena, resolution, inflate=inflation)
    xy = np.asarray(start, dtype=np.float64).reshape(-1)[:2]
    cell = (int(xy[1] // resolution), int(xy[0] // resolution))
    reached = flood_distances(~blocked, cell) >= 0
    rows, cols = reached.shape
    offsets = inflation_offsets(resolution, inflation)
    pad = int(np.abs(offsets).max())
    padded = np.pad(reached, pad)
    grown = np.zeros_like(reached)
    for di, dj in offsets:
        grown |= padded[pad - di : pad - di + rows, pad - dj : pad - dj + cols]
    region: BoolGrid = grown & ~true_maps(arena, resolution).touching
    return region


def coverage(log_odds: ArrayLike, observed: ArrayLike, region: BoolGrid) -> float:
    """The share of ``region`` known free (observed, ``l < 0``), by area for a finer map (see
    the module docstring); NaN for an empty region.

    Raises:
        ValueError: A map whose cells do not nest in the region's.
    """
    free = np.asarray(observed, dtype=bool) & (np.asarray(log_odds) < 0.0)
    k = subdivision(free.shape, region.shape)
    return float(free[refine(region, k)].mean()) if region.any() else math.nan


def map_scores(
    log_odds: ArrayLike, observed: ArrayLike, arena: Arena, region: BoolGrid
) -> dict[str, float]:
    """A map's figures on the arena's frame, the true maps at the region's resolution (see the
    module docstring).

    Raises:
        ValueError: A region not on the arena's frame (an arena whose sides are not whole cells
            of the region, or another arena's region), or a map whose cells do not nest in the
            region's.
    """
    logs = np.asarray(log_odds, dtype=np.float64)
    seen = np.asarray(observed, dtype=bool)
    resolution = arena.width / region.shape[1]
    truth = true_maps(arena, resolution)
    if truth.inside.shape != region.shape:
        raise ValueError(
            f"map_scores needs a region on the arena's frame: the {arena.width} x "
            f"{arena.height} m arena at the region's {resolution:.4g} m cells is "
            f"{truth.inside.shape} cells, the region {region.shape}."
        )
    k = subdivision(logs.shape, region.shape)
    cells = score_cells(logs, seen, truth)
    free = seen & (logs < 0.0)
    area = refine(region, k)
    near_region = refine(truth.surface & dilate(region), k)
    return {
        "coverage": coverage(logs, seen, region),
        "occupied_precision": cells["occupied_precision"],
        "free_precision": mean_or_nan(~refine(truth.inside, k)[free]),
        "surface_recall": mean_or_nan(dilate(logs > 0.0, cells=k)[near_region]),
        "cell_accuracy": cells["cell_accuracy"],
        "never_seen": mean_or_nan(~seen[area]),
        "seen_not_free": mean_or_nan((seen & ~free)[area]),
    }


@dataclass(frozen=True)
class RowSummary:
    """One row's figures (see the module docstring); NaN where there is nothing to summarise."""

    episodes: int
    complete: int
    complete_interval: tuple[float, float]
    collisions: int
    collision_free_interval: tuple[float, float]
    least_clearance: float
    squeezed: int
    squeezed_clearance: float
    coverage_median: float
    coverage_p5: float
    coverage_min: float
    occupied_precision_mean: float
    occupied_precision_min: float
    free_precision_mean: float
    surface_recall_mean: float
    surface_recall_min: float
    never_seen_mean: float
    seen_not_free_mean: float
    distance_median: float
    time_median: float
    timeouts: int
    lost: int
    premature: int
    switches_mean: float
    blacklisted: int
    step_p99_ms: float
    worst_step_ms: float
    evaluation_step_ms: float
    position_rmse_mean: float


def _min(values: Sequence[float]) -> float:
    finite = [v for v in values if not math.isnan(v)]
    return min(finite) if finite else math.nan


def summarize(records: Sequence[ExplorationRecord]) -> RowSummary:
    """One row's summary.

    Raises:
        ValueError: No record.
    """
    n = len(records)
    if n == 0:
        raise ValueError("summarize needs at least one record.")
    complete = sum(r.complete for r in records)
    collisions = sum(r.collided for r in records)
    coverage = [r.coverage for r in records]
    means = [m for r in records if r.step_ms for m in sliding_means(r.step_ms, PERIOD)]
    steps = [t for r in records for t in r.step_ms]
    evaluations = [t for r in records for t in r.evaluation_step_ms]
    return RowSummary(
        episodes=n,
        complete=complete,
        complete_interval=wilson_interval(complete, n),
        collisions=collisions,
        collision_free_interval=wilson_interval(n - collisions, n),
        least_clearance=_min([r.least_clearance for r in records]),
        squeezed=sum(r.squeezed_steps > 0 for r in records),
        squeezed_clearance=_min([r.squeezed_clearance for r in records]),
        coverage_median=median_or_nan(coverage),
        coverage_p5=float(np.percentile(coverage, 5)),
        coverage_min=_min(coverage),
        occupied_precision_mean=mean_or_nan([r.occupied_precision for r in records]),
        occupied_precision_min=_min([r.occupied_precision for r in records]),
        free_precision_mean=mean_or_nan([r.free_precision for r in records]),
        surface_recall_mean=mean_or_nan([r.surface_recall for r in records]),
        surface_recall_min=_min([r.surface_recall for r in records]),
        never_seen_mean=mean_or_nan([r.never_seen for r in records]),
        seen_not_free_mean=mean_or_nan([r.seen_not_free for r in records]),
        distance_median=median_or_nan([r.distance for r in records if r.complete]),
        time_median=median_or_nan([r.time for r in records if r.complete]),
        timeouts=sum(r.status == "timeout" for r in records),
        lost=sum(r.lost for r in records),
        premature=sum(r.premature for r in records),
        switches_mean=mean_or_nan([r.switches for r in records]),
        blacklisted=sum(r.blacklisted for r in records),
        step_p99_ms=float(np.percentile(means, 99)) if means else math.nan,
        worst_step_ms=max(steps) if steps else math.nan,
        evaluation_step_ms=median_or_nan(evaluations),
        position_rmse_mean=mean_or_nan([r.position_rmse for r in records]),
    )


@dataclass(frozen=True)
class Pairing:
    """Two rows on the same seeds (see the module docstring)."""

    both: int
    distance_ratio: float
    time_ratio: float
    first_faster: int
    second_faster: int
    faster_p: float
    first_only: int
    second_only: int
    mcnemar_p: float


def pair(first: Sequence[ExplorationRecord], second: Sequence[ExplorationRecord]) -> Pairing:
    """``first`` against ``second``, layout by layout.

    Raises:
        ValueError: Rows not played on the same seeds, in the same order.
    """
    if [r.seed for r in first] != [r.seed for r in second]:
        raise ValueError("a pairing needs two rows played on the same seeds, in the same order")
    pairs = list(zip(first, second, strict=True))
    both = [(a, b) for a, b in pairs if a.complete and b.complete]
    faster = sum(a.steps < b.steps for a, b in both)
    slower = sum(a.steps > b.steps for a, b in both)
    first_only = sum(a.complete and not b.complete for a, b in pairs)
    second_only = sum(b.complete and not a.complete for a, b in pairs)
    return Pairing(
        both=len(both),
        distance_ratio=median_or_nan([a.distance / b.distance for a, b in both if b.distance > 0]),
        time_ratio=median_or_nan([a.time / b.time for a, b in both if b.time > 0]),
        first_faster=faster,
        second_faster=slower,
        faster_p=sign_test_p(slower, faster),
        first_only=first_only,
        second_only=second_only,
        mcnemar_p=mcnemar_p(first_only, second_only),
    )
