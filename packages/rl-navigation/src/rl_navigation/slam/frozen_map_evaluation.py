"""Localization on a frozen map the SLAM front end built, scored against the simulator's truth
(``FMAP-1``, ``FMAP-2``).

A desk tool: :mod:`rl_navigation.slam` does not import it. The definitions here are frozen before
any gate is registered; a change after registration is the maintainer's decision.

- **Two passes on one layout.** The map pass is ``SLAM-4``'s (:func:`scan_slam_trial`, default
  ``ScanMatchSettings``): ``run_trial``'s wandering robot mapping with ``ScanMatchingSlam`` from its
  noisy start, so the map lies in that start's frame. The localization pass is a second
  ``run_trial`` on the same layout with ``trajectory_seed`` :data:`LOCALIZATION_PASS`: another
  path, other scans, another start error. The map and the scores never share a scan.
- **The map's frame.** :class:`MapFrame` is fitted on the map pass alone (its estimates against
  its truth, Umeyama without scale, :func:`~rl_navigation.slam.evaluation.align_se2`). The
  localization pass's start and covariance are carried into the map's frame for the filter, and
  its truth and dead reckoning into the map's frame for the score.
- **The filters**, all MCL with the same settings (:data:`FROZEN_MAP_SETTINGS`) on the same pass:
  ``slam``, on :class:`~rl_navigation.mapping.likelihood_field.FrozenGridMap` of the map pass's
  grid; ``truth``, the baseline the gates compare with, on the truth rasterised on the same grid's
  frame (:func:`truth_grid`) through the same field and reach; and, reported only, ``exact``, the
  true surfaces' exact distance (:class:`ExactFieldMap`), and ``raycast``, the ray-cast filter on
  the true arena (``SensorMap``), scored in the world's frame.
- **The scores** (:func:`summarize_frozen_map`), per filter, over the scored steps alone: past
  :data:`SETTLE_STEPS`, with the true pose in an observed cell of the frozen SLAM grid. Runs lost
  (position error above :data:`~rl_navigation.estimation.evaluation.LOST_ERROR` at a scored
  step), the mean over runs of each run's position RMSE and mean NEES, and the median and 99th
  percentile over every step of the time from a scan to an estimate (update, pose and covariance;
  one core). Reported beside them: the coverage share, the map's observed share and the runs
  lost at any step.
  Paired: the mean per-seed RMSE excess of ``slam`` over ``truth``, and the ratio of their mean
  NEES. :func:`frozen_map_timing` times the ``slam`` filter alone (``FMAP-2``).

:data:`FROZEN_MAP_ROWS` names the rows (``SLAM-4``'s); :func:`frozen_map_row` runs one over seeds.
The gates (registered 2026-12-02) and the tuning and check figures behind them are TESTING.md's
``FMAP-1`` and ``FMAP-2``.
Imports NumPy, ``rl_navigation.sim``, ``rl_navigation.estimation`` (the core, ``evaluation`` and
the comparison's timing wrapper), the mapping core and the slam package.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial

import numpy as np
from numpy.typing import ArrayLike, NDArray

from rl_navigation.estimation.averages import mean_or_nan
from rl_navigation.estimation.comparison.instrumentation import InstrumentedFactory
from rl_navigation.estimation.evaluation import (
    LOST_ERROR,
    FactoryContext,
    Localizer,
    LocalizerFactory,
    Trial,
    mcl,
    pose_nees,
    run_trial,
)
from rl_navigation.estimation.kalman import symmetrized
from rl_navigation.estimation.maps import ParticleMap
from rl_navigation.estimation.mcl import MclLocalizer, MclSettings
from rl_navigation.estimation.poses import pose_difference
from rl_navigation.mapping.beams import beam_endpoints, require_single_rays
from rl_navigation.mapping.grid import OccupancyGrid
from rl_navigation.mapping.likelihood_field import FrozenGridMap, field_reach
from rl_navigation.sim.geometry import Arena, FloatArray, clearance, surface_distance
from rl_navigation.sim.kinematics import wrap_angle
from rl_navigation.sim.layouts import LayoutParams
from rl_navigation.sim.sensors import RangeSensor
from rl_navigation.slam.evaluation import align_se2, aligned_trajectory_error
from rl_navigation.slam.scan_evaluation import RUN_STEPS, SLAM4_ROWS, Row, scan_slam_trial

# The localization pass's trajectory_seed (run_trial): its streams, all but the layout's.
LOCALIZATION_PASS = 0xB0C

# Steps of a run left out of its RMSE and NEES: the filter settling from its noisy start.
SETTLE_STEPS = 50

# The filter on every map. Tuned on seeds 1 to 50 of row 360 (frozen-map PR 2 and 3 probes,
# 2026-12-01): model_std 0.15, 0.10, 0.05 and 0.03 m with 16 beams, 0.05 m with 32, and 0.05 m
# without beam skip. 0.10 m with 16 beams and skip at 0.2 m lost no run, and its SLAM-map RMSE and
# NEES matched the true-map baseline's (18.0 against 18.3 mm, NEES ratio 1.02); 0.03 m and no skip
# each lost a run, and 32 beams doubled the time for no gain on the SLAM map.
FROZEN_MAP_SETTINGS = MclSettings(model_std=0.10, max_beams=16, skip_distance=0.2)

# The rows: SLAM-4's 5 m rooms (360 beams, its 30 % dropout, 64 beams) and 10 m arena.
FROZEN_MAP_ROWS: dict[str, Row] = {
    "360": SLAM4_ROWS["a"],
    "drop30": SLAM4_ROWS["b"],
    "64": SLAM4_ROWS["c"],
    "big360": SLAM4_ROWS["big360"],
    "big64": SLAM4_ROWS["big64"],
}

# FMAP-2's runs (tuning seeds: timing reads no localization result).
FMAP2_SEEDS = (1, 2, 3)


@dataclass(frozen=True, eq=False)
class MapFrame:
    """Where the map lies in the world: ``world = R map + t`` for positions, headings turned by
    ``R``'s angle.

    Attributes:
        rotation: ``(2, 2)`` ``R``.
        translation: ``(2,)`` ``t`` in metres.
    """

    rotation: FloatArray
    translation: FloatArray

    @classmethod
    def fit(cls, estimates: ArrayLike, truth: ArrayLike) -> "MapFrame":
        """The frame that best carries a run's map-frame estimates onto its truth (``(T, 3)``
        each; positions only, Umeyama without scale)."""
        estimates = np.asarray(estimates, dtype=np.float64)
        truth = np.asarray(truth, dtype=np.float64)
        rotation, translation = align_se2(estimates[:, :2], truth[:, :2])
        return cls(rotation, translation)

    @property
    def heading(self) -> float:
        """The frame's turn in radians."""
        return math.atan2(self.rotation[1, 0], self.rotation[0, 0])

    def to_world(self, poses: ArrayLike) -> FloatArray:
        """``(T, 3)`` map-frame poses in the world's frame, headings in ``[-pi, pi)``."""
        poses = np.asarray(poses, dtype=np.float64).reshape(-1, 3)
        positions = poses[:, :2] @ self.rotation.T + self.translation
        return np.column_stack([positions, wrap_angle(poses[:, 2] + self.heading)])

    def to_map(self, poses: ArrayLike) -> FloatArray:
        """``(T, 3)`` world poses in the map's frame, headings in ``[-pi, pi)``."""
        poses = np.asarray(poses, dtype=np.float64).reshape(-1, 3)
        positions = (poses[:, :2] - self.translation) @ self.rotation
        return np.column_stack([positions, wrap_angle(poses[:, 2] - self.heading)])

    def covariance_to_map(self, covariance: ArrayLike) -> FloatArray:
        """A ``(3, 3)`` world pose covariance in the map's frame: ``J C J^T``,
        ``J = diag(R^T, 1)``."""
        jacobian = np.eye(3)
        jacobian[:2, :2] = self.rotation.T
        return symmetrized(jacobian @ np.asarray(covariance, dtype=np.float64) @ jacobian.T)


@dataclass(frozen=True, eq=False)
class ExactFieldMap:
    """The true surfaces' exact distance (:func:`~rl_navigation.sim.geometry.surface_distance`,
    from either side) as a :class:`ParticleMap` in the map's frame: the likelihood field with no
    grid (reported only, ``exact``). Free space is the true arena's.

    Attributes:
        arena: The true arena.
        sensor: The lidar.
        frame: Where the map's frame lies in the world.
        reach: The residual's clamp in metres.
    """

    arena: Arena
    sensor: RangeSensor
    frame: MapFrame
    reach: float

    def __post_init__(self) -> None:
        require_single_rays(self.sensor)

    @property
    def min_range(self) -> float:
        return self.sensor.min_range

    @property
    def max_range(self) -> float:
        return self.sensor.max_range

    @property
    def noise_std(self) -> float:
        return self.sensor.noise_std

    @property
    def num_readings(self) -> int:
        return self.sensor.num_readings

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        corners = np.array(
            [[0.0, 0.0, 0.0], [self.arena.width, 0.0, 0.0], [0.0, self.arena.height, 0.0]]
            + [[self.arena.width, self.arena.height, 0.0]]
        )
        in_map = self.frame.to_map(corners)[:, :2]
        low, high = in_map.min(axis=0), in_map.max(axis=0)
        return float(low[0]), float(low[1]), float(high[0]), float(high[1])

    def _in_world(self, points: FloatArray) -> FloatArray:
        world: FloatArray = points @ self.frame.rotation.T + self.frame.translation
        return world

    def free(self, points: ArrayLike, margin: float) -> NDArray[np.bool_]:
        at = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        free: NDArray[np.bool_] = clearance(self.arena, self._in_world(at)) > margin
        return free

    def passable(self, points: ArrayLike, margin: float) -> NDArray[np.bool_]:
        return self.free(points, margin)

    def beam_residuals(self, poses: ArrayLike, readings: ArrayLike, beams: ArrayLike) -> FloatArray:
        poses = np.asarray(poses, dtype=np.float64).reshape(-1, 3)
        local = beam_endpoints(self.sensor, readings, beams)
        cos, sin = np.cos(poses[:, 2:3]), np.sin(poses[:, 2:3])
        x = poses[:, 0:1] + cos * local[:, 0] - sin * local[:, 1]
        y = poses[:, 1:2] + sin * local[:, 0] + cos * local[:, 1]
        ends = self._in_world(np.column_stack([x.ravel(), y.ravel()]))
        distances = surface_distance(self.arena, ends)
        residuals: FloatArray = np.minimum(distances, self.reach).reshape(x.shape)
        return residuals


def truth_grid(arena: Arena, grid: OccupancyGrid, frame: MapFrame) -> OccupancyGrid:
    """The true arena rasterised on ``grid``'s cells in the map's frame: a cell is occupied when
    its centre lies within half a cell of a true surface (``true_maps``' rule), free otherwise, and
    every cell observed."""
    rows, cols = grid.shape
    res = grid.resolution
    jj, ii = np.meshgrid(np.arange(cols), np.arange(rows))
    centres = np.column_stack(
        [grid.origin[0] + (jj.ravel() + 0.5) * res, grid.origin[1] + (ii.ravel() + 0.5) * res]
    )
    world = centres @ frame.rotation.T + frame.translation
    occupied = (clearance(arena, world) <= res / 2.0).reshape(grid.shape)
    model = grid.model
    log_odds = np.where(occupied, model.l_max, model.l_min)
    return OccupancyGrid(grid.sensor, grid.shape, res, model, grid.origin, log_odds=log_odds)


@dataclass(frozen=True, eq=False)
class FilterRun:
    """One filter's localization pass.

    Attributes:
        trial: ``run_trial``'s record in the filter's own frame (truth and dead reckoning carried
            into the map's frame for a filter on a map).
        step_seconds: ``(T,)`` each step's time from scan to estimate.
        in_map: ``(T,)`` whether each step's true pose, in the map's frame, lies in an observed
            cell of the frozen SLAM grid (the same for every filter of a pass).
    """

    trial: Trial
    step_seconds: FloatArray
    in_map: NDArray[np.bool_]


@dataclass(frozen=True, eq=False)
class FrozenMapRun:
    """One seed's map pass and localization passes.

    Attributes:
        seed: The seed.
        frame: The map's frame, from the map pass.
        map_ate: The map pass's position RMSE after alignment, in metres.
        observed_share: The share of the frozen grid's cells some scan observed (the grid is the
            arena grown by 1 m on every side).
        filters: Each filter's run, by name (``slam``, ``truth``, ``exact``, ``raycast``).
    """

    seed: int
    frame: MapFrame
    map_ate: float
    observed_share: float
    filters: Mapping[str, FilterRun]


def observed_at(frozen: FrozenGridMap, poses: ArrayLike) -> NDArray[np.bool_]:
    """``(T,)``: whether each of the ``(T, 3)`` map-frame poses lies in an observed cell of
    ``frozen`` (False off the grid)."""
    poses = np.asarray(poses, dtype=np.float64).reshape(-1, 3)
    res = frozen.field.resolution
    cols = np.floor((poses[:, 0] - frozen.field.origin[0]) / res).astype(np.intp)
    rows = np.floor((poses[:, 1] - frozen.field.origin[1]) / res).astype(np.intp)
    n_rows, n_cols = frozen.observed.shape
    inside = (rows >= 0) & (cols >= 0) & (rows < n_rows) & (cols < n_cols)
    observed: NDArray[np.bool_] = (
        inside & frozen.observed[np.clip(rows, 0, n_rows - 1), np.clip(cols, 0, n_cols - 1)]
    )
    return observed


def map_factory(space: ParticleMap, frame: MapFrame, settings: MclSettings) -> LocalizerFactory:
    """A factory of MCL on ``space``, a map in ``frame``: the trial's world start and covariance
    are carried into the map's frame, and the trial's robot radius replaces ``settings``'."""

    def make(context: FactoryContext) -> Localizer:
        return MclLocalizer(
            space,
            context.odometry,
            frame.to_map(context.start[None])[0],
            frame.covariance_to_map(context.covariance),
            rng=context.rng,
            settings=replace(settings, robot_radius=context.robot_radius),
        )

    return make


def localization_pass(
    seed: int,
    sensor: RangeSensor,
    frozen: FrozenGridMap,
    frame: MapFrame,
    factory: LocalizerFactory,
    on_map: bool,
    *,
    steps: int,
    dropout_prob: float | None,
    layout_params: LayoutParams | None,
) -> FilterRun:
    """One localization pass (``trajectory_seed`` :data:`LOCALIZATION_PASS`) of the filter
    ``factory`` builds, timed per step. Which steps are in the map is looked up in ``frozen``
    with the truth carried into ``frame``; the trial's truth and dead reckoning are carried there
    too when ``on_map``, and left in the world's frame otherwise (the ray cast)."""
    timed = InstrumentedFactory(factory)
    trial = run_trial(
        seed,
        sensor,
        steps=steps,
        dropout_prob=dropout_prob,
        layout_params=layout_params,
        make_localizer=timed,
        trajectory_seed=LOCALIZATION_PASS,
    )
    in_map = observed_at(frozen, frame.to_map(trial.true_poses))
    if on_map:
        trial = replace(
            trial,
            true_poses=frame.to_map(trial.true_poses),
            dead_reckoning=frame.to_map(trial.dead_reckoning),
        )
    assert timed.built is not None
    return FilterRun(trial, np.array(timed.built.step_seconds, dtype=np.float64), in_map)


def frozen_map_trial(
    seed: int,
    sensor: RangeSensor,
    *,
    settings: MclSettings = FROZEN_MAP_SETTINGS,
    steps: int = RUN_STEPS,
    dropout_prob: float | None = None,
    layout_params: LayoutParams | None = None,
    references: bool = True,
) -> FrozenMapRun:
    """One seed's map pass, then the localization pass for each filter (see the module
    docstring); ``references`` False runs ``slam`` and ``truth`` only."""
    run = scan_slam_trial(
        seed, sensor, steps=steps, dropout_prob=dropout_prob, layout_params=layout_params
    )
    if run.grid is None:  # pragma: no cover -- scan_slam_trial always keeps its grid
        raise ValueError("frozen_map_trial needs the map pass's grid.")
    frame = MapFrame.fit(run.trial.estimates, run.trial.true_poses)
    reach = field_reach(sensor.noise_std, settings.model_std)
    frozen = FrozenGridMap.from_grid(run.grid, reach=reach)
    spaces: dict[str, ParticleMap] = {
        "slam": frozen,
        "truth": FrozenGridMap.from_grid(truth_grid(run.arena, run.grid, frame), reach=reach),
    }
    if references:
        spaces["exact"] = ExactFieldMap(run.arena, sensor, frame, reach)
    localize = partial(
        localization_pass,
        seed,
        sensor,
        frozen,
        frame,
        steps=steps,
        dropout_prob=dropout_prob,
        layout_params=layout_params,
    )
    filters = {
        name: localize(map_factory(space, frame, settings), True) for name, space in spaces.items()
    }
    if references:
        filters["raycast"] = localize(mcl(settings), False)
    return FrozenMapRun(
        seed=seed,
        frame=frame,
        map_ate=aligned_trajectory_error(run.trial.estimates[:, :2], run.trial.true_poses[:, :2]),
        observed_share=float(frozen.observed.mean()),
        filters=filters,
    )


def scored_steps(run: FilterRun) -> NDArray[np.bool_]:
    """``(T,)`` the steps scored: past :data:`SETTLE_STEPS`, with the true pose in the map."""
    scored = run.in_map.copy()
    scored[:SETTLE_STEPS] = False
    return scored


def _scores(run: FilterRun) -> tuple[bool, bool, float, float]:
    """A run's (lost at a scored step, lost at any step, RMSE and mean NEES over the scored
    steps; NaN when none is scored)."""
    trial = run.trial
    error = pose_difference(trial.estimates, trial.true_poses)
    position = np.hypot(error[:, 0], error[:, 1])
    scored = scored_steps(run)
    if not scored.any():
        return False, bool(position.max(initial=0.0) > LOST_ERROR), math.nan, math.nan
    return (
        bool(position[scored].max() > LOST_ERROR),
        bool(position.max(initial=0.0) > LOST_ERROR),
        float(np.sqrt(np.mean(position[scored] ** 2))),
        float(pose_nees(trial)[scored].mean()),
    )


def _finite_mean(values: ArrayLike) -> float:
    """The mean of the finite values: over the runs with any scored step (NaN when none has)."""
    array = np.asarray(values, dtype=np.float64)
    return mean_or_nan(array[np.isfinite(array)])


def summarize_frozen_map(runs: Sequence[FrozenMapRun]) -> dict[str, float]:
    """A row's figures over its runs, every filter scored on the same steps.

    **Scored steps** (:func:`scored_steps`): past :data:`SETTLE_STEPS`, with the true pose, in the
    map's frame, in an observed cell of the frozen SLAM grid (the maintainer's choice,
    2026-12-02: the score is localization on the map, not the wander's coverage of it). The RMSE
    and the mean NEES of a run are over its scored steps; a filter's row figures are the means
    over its runs that were not lost (and have a scored step), so accuracy and losses are gated
    apart (the maintainer's choice, 2026-12-02, as ``SLAM-4`` reports its error beside its
    failures). The paired ``rmse_excess_mean`` and ``nees_ratio`` take only the seeds where
    neither ``slam`` nor ``truth`` was lost (``paired_runs`` of them). **Lost**: a run is lost
    when its position error exceeds :data:`~rl_navigation.estimation.evaluation.LOST_ERROR` at
    any scored step. So a filter that
    goes astray outside the map and is still more than that off when the robot comes back in is
    lost; one that recovers before the robot comes back is not. ``<name>_lost_whole_run``, the
    old rule over every step, is reported beside it, as are ``coverage_share`` (scored steps over
    steps past the settling, pooled over runs) and ``observed_share_mean`` (the map's observed
    cells), so the effect of coverage stays visible.

    Returns:
        ``runs``, ``map_ate_mean``, ``observed_share_mean``, ``coverage_share``; per filter
        ``<name>_lost``, ``_lost_whole_run``, ``_rmse_mean``, ``_nees_mean``,
        ``_update_ms_median`` and ``_update_ms_p99`` (every step timed); and, over the
        ``paired_runs`` seeds where neither is lost, ``rmse_excess_mean`` (mean per-seed RMSE of
        ``slam`` less ``truth``) and ``nees_ratio`` (mean NEES of ``slam`` over that of
        ``truth``).

    Raises:
        ValueError: No runs, or runs without ``slam`` and ``truth``.
    """
    if not runs or not all({"slam", "truth"} <= set(run.filters) for run in runs):
        raise ValueError("summarize_frozen_map needs runs, each with a slam and a truth filter.")
    settled = sum(max(len(r.filters["slam"].in_map) - SETTLE_STEPS, 0) for r in runs)
    scored = sum(int(scored_steps(r.filters["slam"]).sum()) for r in runs)
    summary = {
        "runs": float(len(runs)),
        "map_ate_mean": float(np.mean([r.map_ate for r in runs])),
        "observed_share_mean": float(np.mean([r.observed_share for r in runs])),
        "coverage_share": scored / settled if settled else math.nan,
    }
    names = [name for name in runs[0].filters if all(name in r.filters for r in runs)]
    scores = {name: np.array([_scores(r.filters[name]) for r in runs]) for name in names}
    for name in names:
        seconds = np.concatenate([r.filters[name].step_seconds for r in runs]) * 1e3
        summary[f"{name}_lost"] = float(scores[name][:, 0].sum())
        summary[f"{name}_lost_whole_run"] = float(scores[name][:, 1].sum())
        kept = scores[name][:, 0] == 0.0  # runs not lost
        summary[f"{name}_rmse_mean"] = _finite_mean(scores[name][kept, 2])
        summary[f"{name}_nees_mean"] = _finite_mean(scores[name][kept, 3])
        summary[f"{name}_update_ms_median"] = float(np.median(seconds))
        summary[f"{name}_update_ms_p99"] = float(np.quantile(seconds, 0.99))
    paired = (scores["slam"][:, 0] == 0.0) & (scores["truth"][:, 0] == 0.0)
    slam, truth = scores["slam"][paired], scores["truth"][paired]
    summary["paired_runs"] = float(paired.sum())
    summary["rmse_excess_mean"] = _finite_mean(slam[:, 2] - truth[:, 2])
    summary["nees_ratio"] = _finite_mean(slam[:, 3]) / _finite_mean(truth[:, 3])
    return summary


def frozen_map_runs(
    name: str,
    seeds: Sequence[int],
    settings: MclSettings = FROZEN_MAP_SETTINGS,
    references: bool = True,
) -> list[FrozenMapRun]:
    """Row ``name``'s (:data:`FROZEN_MAP_ROWS`) runs, one per seed of ``seeds``."""
    row = FROZEN_MAP_ROWS[name]
    sensor = row.sensor()
    return [
        frozen_map_trial(
            seed,
            sensor,
            settings=settings,
            steps=row.steps,
            dropout_prob=row.dropout_prob,
            layout_params=row.layout_params,
            references=references,
        )
        for seed in seeds
    ]


def frozen_map_row(
    name: str,
    seeds: Sequence[int],
    settings: MclSettings = FROZEN_MAP_SETTINGS,
    references: bool = True,
) -> dict[str, float]:
    """``FMAP-1`` row ``name`` (:data:`FROZEN_MAP_ROWS`) over ``seeds``, summarised."""
    return summarize_frozen_map(frozen_map_runs(name, seeds, settings, references))


def frozen_map_timing(
    seeds: Sequence[int] = FMAP2_SEEDS, settings: MclSettings = FROZEN_MAP_SETTINGS
) -> dict[str, float]:
    """``FMAP-2``: the median and p99 time from scan to estimate, in milliseconds, of the ``slam``
    filter on row 360 over the runs of ``seeds``, one process, and the steps timed."""
    runs = frozen_map_runs("360", seeds, settings, references=False)
    seconds = np.concatenate([run.filters["slam"].step_seconds for run in runs])
    return {
        "update_ms_median": float(np.median(seconds) * 1e3),
        "update_ms_p99": float(np.quantile(seconds, 0.99) * 1e3),
        "updates": float(len(seconds)),
    }
