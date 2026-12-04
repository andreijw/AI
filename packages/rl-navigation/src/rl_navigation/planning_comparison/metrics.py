"""The comparison's statistics over episode records, and its registered gates.

- :attr:`RowSummary.success_interval` uses :func:`~rl_navigation.stats.wilson_interval`.
- :func:`spl`: success weighted by path length (Anderson et al., 2018), the mean over episodes of
  ``S l / max(p, l)`` with ``S`` success, ``l`` the shortest length and ``p`` the length driven.
- :func:`common_successes`: median path length and time to goal of two rows on the layouts both
  reached, so that neither row's median is helped by the layouts it failed.
- :func:`mcnemar`: the exact McNemar test of two rows played on the same layouts, the two-sided
  binomial test (``p = 1/2``) on the discordant pairs.
- :func:`summarize`, :data:`GATE_SETS` and :func:`gate_verdicts`: each planner family's
  registered gates, judged on its nominal rows: the HC-SR04 rows' G1 to G3d (registered with the
  plan, 2026-11-13, before any judged run; :data:`GATES`) and the lidar rows' L1 to L3d
  (registered after their tuning run, before theirs), the SLAM rows' S1c to S6d (registered
  after theirs, 2026-12-03), and :func:`speed_verdict` for G4, L4 and S4. A gate holds any of
  :class:`Gate`'s bounds: success, collisions, clearance, episodes equal to another row's, the
  time ratio against a reference row, the pose RMSE's mean and 95th percentile, divergences.
- The SLAM rows' pose errors: each episode's RMSE over its acts, their mean and 95th percentile
  over the episodes, the largest single error, and the undetected divergences (an episode whose
  error passed :data:`DIVERGENCE_M` at an act before its halting act, if it halted).
"""

import dataclasses
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from rl_navigation.planning import NavigatorParams
from rl_navigation.planning_comparison.episodes import EpisodeRecord
from rl_navigation.planning_comparison.records import Row
from rl_navigation.stats import wilson_interval

#: Steps in a replan period, the window of G4's sliding mean.
REPLAN_PERIOD = NavigatorParams().replan_every

#: Slack for comparing a measurement with a bound that is a sum of decimals (0.1 + 0.01).
_TOLERANCE = 1e-9

#: The position error in metres past which a SLAM row's estimate has diverged: the robot's radius
#: (0.1 m) plus the continuous rows' margin (0.05 m). Past it, a plan inflated for the estimate no
#: longer keeps the true robot clear, even with no follower error.
DIVERGENCE_M = 0.15

#: G4's bounds in milliseconds (the maintainer's decision, 2026-11-13; L4's too): the 99th
#: percentile of the sliding mean over one replan period, and every single step.
SLIDING_P99_MS, STEP_MAX_MS = 15.0, 100.0


def spl(records: Sequence[EpisodeRecord]) -> float:
    """Success weighted by path length: the mean of ``S l / max(p, l)``."""
    return float(
        np.mean(
            [r.success * r.shortest_length / max(r.path_length, r.shortest_length) for r in records]
        )
    )


def _paired(
    first: Sequence[EpisodeRecord], second: Sequence[EpisodeRecord]
) -> list[tuple[EpisodeRecord, EpisodeRecord]]:
    if [r.seed for r in first] != [r.seed for r in second]:
        raise ValueError("a pairing needs two rows played on the same seeds, in the same order")
    return list(zip(first, second, strict=True))


@dataclass(frozen=True)
class McNemar:
    """Discordant pairs and the exact two-sided p-value."""

    first_only: int
    second_only: int
    p_value: float


def mcnemar(first: Sequence[EpisodeRecord], second: Sequence[EpisodeRecord]) -> McNemar:
    """The exact McNemar test of two rows' successes, layout by layout.

    Raises:
        ValueError: If the rows were not played on the same seeds.
    """
    pairs = _paired(first, second)
    b = sum(a.success and not c.success for a, c in pairs)
    c = sum(not a.success and other.success for a, other in pairs)
    n = b + c
    tail = sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2**n
    return McNemar(b, c, min(1.0, 2.0 * tail))


@dataclass(frozen=True)
class CommonSuccesses:
    """Medians on the layouts both rows reached (NaN when there are none)."""

    count: int
    first_path: float
    second_path: float
    first_time: float
    second_time: float


def common_successes(
    first: Sequence[EpisodeRecord], second: Sequence[EpisodeRecord]
) -> CommonSuccesses:
    """Median path length and time to goal of each row on the layouts both reached.

    Raises:
        ValueError: If the rows were not played on the same seeds.
    """
    both = [(a, b) for a, b in _paired(first, second) if a.success and b.success]
    if not both:
        return CommonSuccesses(0, math.nan, math.nan, math.nan, math.nan)
    return CommonSuccesses(
        len(both),
        float(np.median([a.path_length for a, _ in both])),
        float(np.median([b.path_length for _, b in both])),
        float(np.median([a.time for a, _ in both])),
        float(np.median([b.time for _, b in both])),
    )


def sliding_means(step_ms: Sequence[float], period: int = REPLAN_PERIOD) -> list[float]:
    """The mean of every window of ``period`` consecutive steps (one, of all, if shorter)."""
    if len(step_ms) <= period:
        return [float(np.mean(step_ms))]
    window = np.convolve(step_ms, np.ones(period) / period, mode="valid")
    return [float(v) for v in window]


@dataclass(frozen=True)
class RowSummary:
    """One row's outcomes, clearance and step times, and (for a SLAM row) its halts and pose
    errors: NaN and 0 for a row with no estimate."""

    episodes: int
    successes: int
    collisions: int
    timeouts: int
    spl: float
    min_clearance: float
    clearance_p5: float
    reduced_margin: int
    step_ms_max: float
    sliding_ms_p99: float
    time_to_goal_median: float
    halted: int = 0
    divergences: int = 0
    pose_rmse_mean: float = math.nan
    pose_rmse_p95: float = math.nan
    pose_error_max: float = math.nan
    heading_rmse_mean: float = math.nan

    @property
    def success_rate(self) -> float:
        return self.successes / self.episodes

    @property
    def collision_rate(self) -> float:
        return self.collisions / self.episodes

    @property
    def success_interval(self) -> tuple[float, float]:
        """The success rate's Wilson 95 % interval."""
        return wilson_interval(self.successes, self.episodes)


def _rms(values: Sequence[float]) -> float:
    return math.sqrt(float(np.mean(np.square(values))))


def _diverged(record: EpisodeRecord) -> bool:
    """Whether the position error passed :data:`DIVERGENCE_M` undetected: at an act before the
    halting one (the detector's own act aside), or at any act of an episode that did not halt."""
    errors = record.position_error[:-1] if record.halted else record.position_error
    return any(e > DIVERGENCE_M for e in errors)


def summarize(records: Sequence[EpisodeRecord], period: int = REPLAN_PERIOD) -> RowSummary:
    """A row's summary. ``reduced_margin`` counts the episodes whose plans stepped down the
    margin ladder; the sliding means of every episode are pooled before their 99th percentile;
    ``time_to_goal_median`` is over the successes only (NaN without one). The pose errors are over
    the episodes that have them, every outcome included (a lost episode's errors up to its halt):
    each one's RMSE over its acts, then their mean and 95th percentile; ``divergences`` counts
    those whose error passed :data:`DIVERGENCE_M` before any halt: at an act before the halting
    act, so an episode that diverged and later halted counts too.

    Raises:
        ValueError: If there are no records.
    """
    if not records:
        raise ValueError("a row needs at least one episode")
    clearances = [r.min_clearance for r in records]
    means = [m for r in records for m in sliding_means(r.step_ms, period)]
    times = [r.time for r in records if r.success]
    estimated = [r for r in records if r.position_error]
    rmse = [_rms(r.position_error) for r in estimated]
    return RowSummary(
        episodes=len(records),
        successes=sum(r.success for r in records),
        collisions=sum(r.collision for r in records),
        timeouts=sum(r.timeout for r in records),
        spl=spl(records),
        min_clearance=min(clearances),
        clearance_p5=float(np.quantile(clearances, 0.05)),
        reduced_margin=sum(r.ladder_level is not None and r.ladder_level > 0 for r in records),
        step_ms_max=max(r.plan_ms_max for r in records),
        sliding_ms_p99=float(np.quantile(means, 0.99)),
        time_to_goal_median=float(np.median(times)) if times else math.nan,
        halted=sum(r.halted for r in records),
        divergences=sum(_diverged(r) for r in estimated),
        pose_rmse_mean=float(np.mean(rmse)) if rmse else math.nan,
        pose_rmse_p95=float(np.quantile(rmse, 0.95)) if rmse else math.nan,
        pose_error_max=max((max(r.position_error) for r in estimated), default=math.nan),
        heading_rmse_mean=(
            float(np.mean([_rms(r.heading_error) for r in estimated])) if estimated else math.nan
        ),
    )


@dataclass(frozen=True)
class Gate:
    """A registered gate on one planner row's nominal episodes: every bound it gives must hold
    (a bound left None is not part of the gate).

    Args:
        name: The gate's name.
        row: The planner row it judges.
        min_success: The least success rate, or None.
        max_collision_rate: The largest share of episodes ending in a collision, or None.
        min_clearance: The least clearance over the robot's radius in metres, or None.
        same_as: A planner row the judged row must equal episode by episode, step times aside
            (both played in the run), or None.
        reference: A planner row the judged row is measured against (played in the run), or
            None.
        max_time_ratio: The largest ratio of the judged row's median time to goal over the
            reference's, both on the layouts both reached, or None.
        max_pose_rmse_mean: The largest mean over episodes of each episode's position RMSE in
            metres, or None (a row with no pose errors fails it).
        max_pose_rmse_p95: The largest 95th percentile over episodes of that RMSE, or None.
        max_divergences: The most undetected divergences (:data:`DIVERGENCE_M`), or None.
    """

    name: str
    row: str
    min_success: float | None = None
    max_collision_rate: float | None = None
    min_clearance: float | None = None
    same_as: str | None = None
    reference: str | None = None
    max_time_ratio: float | None = None
    max_pose_rmse_mean: float | None = None
    max_pose_rmse_p95: float | None = None
    max_divergences: int | None = None

    def bound_text(self) -> str:
        parts = []
        if self.min_success is not None:
            parts.append(f"success ≥ {self.min_success * 100:g}%")
        if self.max_collision_rate is not None:
            parts.append(
                "no collision"
                if self.max_collision_rate == 0
                else f"collisions ≤ {self.max_collision_rate * 100:g}%"
            )
        if self.min_clearance is not None:
            parts.append(f"min clearance ≥ r + {self.min_clearance:g} m")
        if self.max_time_ratio is not None:
            parts.append(
                f"median time ≤ {self.max_time_ratio:g} × {self.reference}'s on common successes"
            )
        if self.max_pose_rmse_mean is not None:
            parts.append(f"pose RMSE mean ≤ {self.max_pose_rmse_mean * 1e3:g} mm")
        if self.max_pose_rmse_p95 is not None:
            parts.append(f"its 95th percentile ≤ {self.max_pose_rmse_p95 * 1e3:g} mm")
        if self.max_divergences is not None:
            parts.append(f"undetected divergences ≤ {self.max_divergences}")
        return ", ".join(parts)

    def passes(self, summary: "RowSummary", robot_radius: float) -> bool:
        """Whether ``summary``'s own measures hold every bound of the gate (``same_as`` and the
        time ratio, which need a second row, aside)."""

        def at_most(value: float, bound: float | None) -> bool:
            return bound is None or value <= bound + _TOLERANCE  # NaN fails

        return (
            (self.min_success is None or summary.success_rate >= self.min_success)
            and at_most(summary.collision_rate, self.max_collision_rate)
            and (
                self.min_clearance is None
                or summary.min_clearance >= robot_radius + self.min_clearance - _TOLERANCE
            )
            and at_most(summary.pose_rmse_mean, self.max_pose_rmse_mean)
            and at_most(summary.pose_rmse_p95, self.max_pose_rmse_p95)
            and (self.max_divergences is None or summary.divergences <= self.max_divergences)
        )


#: The HC-SR04 rows' gates, registered with the plan (2026-11-13), judged on layouts 30000 to
#: 30499.
GATES = (
    Gate("G1", "P-true-c", 0.98, 0.0, 0.01),
    Gate("G2", "P-true-d", 0.97, 0.005, 0.005),
    Gate("G3c", "P-online-c", 0.93, 0.02, None),
    Gate("G3d", "P-online-d", 0.93, 0.02, None),
)


@dataclass(frozen=True)
class GateSet:
    """One planner family's registered gates.

    Args:
        family: The family (the prefix of its rows' names).
        label: What its rows are, for the report's sub-heading.
        registered: When and how the gates were registered, opening the report's gate list.
        gates: The gates on its nominal rows.
        speed_gate: The name of its speed gate (on its nominal rows).
        time_to_goal: Whether a report holding its rows gives each row's median time to goal.
        speed_bounds: The speed gate's bounds in milliseconds, the 99th percentile of the sliding
            mean and every step (G4's by default), or None while they are not registered: its
            rows' step times are then reported only.
        reported_references: The reference row of each of its rows no gate measures against one
            (a row reported only), which the report pairs it with as it pairs the gated rows with
            their gates' ``reference``.

    Raises:
        ValueError: A row with two references: two gates naming different ones, or a reported
            reference for a row a gate already gives one.
    """

    family: str
    label: str
    registered: str
    gates: tuple[Gate, ...]
    speed_gate: str
    time_to_goal: bool = False
    speed_bounds: tuple[float, float] | None = (SLIDING_P99_MS, STEP_MAX_MS)
    reported_references: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        named: dict[str, str] = {}
        for gate in self.gates:
            if gate.reference is None:
                continue
            if named.setdefault(gate.row, gate.reference) != gate.reference:
                raise ValueError(
                    f"{gate.row} has two references: {named[gate.row]} and {gate.reference}"
                )
        both = sorted(set(named) & set(self.reported_references))
        if both:
            raise ValueError(f"{both[0]} has a gate's reference and a reported reference")

    @property
    def references(self) -> dict[str, str]:
        """Each of its rows' reference row (a row of another family, the same navigator on the
        truth): its gates' ``reference``, then the reported rows'. A run that plays a family's
        rows only as these references does not judge that family."""
        gated = {g.row: g.reference for g in self.gates if g.reference is not None}
        return {**gated, **self.reported_references}


#: Each planner family's gates, in the report's order.
GATE_SETS = {
    "P": GateSet("P", "HC-SR04 rows", "Registered with the plan (2026-11-13)", GATES, "G4"),
    "L": GateSet(
        "L",
        "Lidar rows",
        "Registered by the maintainer (2026-12-01) after the tuning run on layouts 10000 to "
        "10199 (L-online-c 199 and L-online-d 198 of 200, no collision; the solo L4 run's "
        "sliding p99 at most 13.39 ms): L3 at the bound a run of 500 passes with probability "
        "at least 0.95 at the tuning rate (failures + 1) / 200, SLAM-4's rule",
        (
            Gate("L1", "L-true-c", 0.98, 0.0, 0.01, same_as="P-true-c"),
            Gate("L2", "L-true-d", 0.97, 0.005, 0.005, same_as="P-true-d"),
            Gate("L3c", "L-online-c", 0.982, 0.0, None),
            Gate("L3d", "L-online-d", 0.976, 0.0, None),
        ),
        "L4",
        time_to_goal=True,
    ),
    "S": GateSet(
        "S",
        "SLAM rows",
        "Registered by the maintainer (2026-12-03) after the tuning run on layouts 10000 to "
        "10199 (S-slam-c and S-slam-d 199 of 200 each, no collision, none lost, no divergence; "
        "the solo S4 run on one core at most 20.55 ms), before layouts 70000 to 70499 were read: "
        "S1 and S6 at the bound a run of 500 passes with probability at least 0.95 at the tuning "
        "rate (count + 1) / 200 (SLAM-4's rule), S3 and S5 at the 95th percentile of 20,000 "
        "simulated 500-layout runs resampled from the tuning layouts (FMAP-1's rule), S2 at the "
        "navigator's margin, S4 on one core",
        tuple(
            gate
            for kind, ratio, mean, p95 in (
                ("c", 1.016, 0.0232, 0.0356),
                ("d", 1.043, 0.0233, 0.0330),
            )
            for gate in (
                Gate(f"S1{kind}", f"S-slam-{kind}", min_success=0.982),
                Gate(f"S2{kind}", f"S-slam-{kind}", max_collision_rate=0.0, min_clearance=0.05),
                Gate(
                    f"S3{kind}",
                    f"S-slam-{kind}",
                    reference=f"L-true-{kind}",
                    max_time_ratio=ratio,
                ),
                Gate(
                    f"S5{kind}",
                    f"S-slam-{kind}",
                    max_pose_rmse_mean=mean,
                    max_pose_rmse_p95=p95,
                ),
                Gate(f"S6{kind}", f"S-slam-{kind}", max_divergences=5),
            )
        ),
        "S4",
        time_to_goal=True,
        speed_bounds=(22.0, STEP_MAX_MS),
        reported_references={"S-slam-c-noisy": "L-true-c"},
    ),
}


@dataclass(frozen=True)
class GateVerdict:
    """A gate on its row. ``same`` is whether the row equals the gate's ``same_as`` row episode
    by episode: None when the gate has none or that row was not played (the gate then fails).
    ``time_ratio`` is the row's median time to goal over its ``reference``'s on the layouts both
    reached: None when the gate has no reference, the reference was not played or no layout was
    reached by both (a gate with a ``max_time_ratio`` then fails)."""

    gate: Gate
    summary: RowSummary
    passed: bool
    same: bool | None = None
    time_ratio: float | None = None


def _played_alike(first: Row, second: Row) -> bool:
    """Every episode the same, step times aside (they are measured, not played)."""
    return [dataclasses.replace(e, step_ms=()) for e in first.episodes] == [
        dataclasses.replace(e, step_ms=()) for e in second.episodes
    ]


def gate_verdicts(nominal: Mapping[str, Row]) -> list[GateVerdict]:
    """Each gate of every family whose row is in ``nominal`` (planner row name to its nominal
    row), judged with that row's robot radius."""
    verdicts = []
    for gate in (g for gate_set in GATE_SETS.values() for g in gate_set.gates):
        if gate.row not in nominal:
            continue
        row = nominal[gate.row]
        summary = summarize(row.episodes)
        same = None
        if gate.same_as is not None and gate.same_as in nominal:
            same = _played_alike(row, nominal[gate.same_as])
        ratio = None
        if gate.reference is not None and gate.reference in nominal:
            common = common_successes(row.episodes, nominal[gate.reference].episodes)
            ratio = common.first_time / common.second_time if common.count else None
        passed = (
            gate.passes(summary, row.robot_radius)
            and (gate.same_as is None or same is True)
            and (
                gate.max_time_ratio is None
                or (ratio is not None and ratio <= gate.max_time_ratio + _TOLERANCE)
            )
        )
        verdicts.append(GateVerdict(gate, summary, passed, same, ratio))
    return verdicts


#: The rows G4 judges: ``"nominal"``, each planner's nominal row, or ``"every"``, every planner row
#: of the sweep too. Nominal: the four planner rows at nominal sensors, the perturbed rows' timings
#: reported, not gated (the maintainer's decision, 2026-11-15).
G4_SCOPES = ("nominal", "every")
G4_SCOPE = "nominal"


@dataclass(frozen=True)
class SpeedVerdict:
    sliding_ms_p99: float
    step_ms_max: float
    passed: bool


def speed_verdict(
    summary: RowSummary, bounds: tuple[float, float] = (SLIDING_P99_MS, STEP_MAX_MS)
) -> SpeedVerdict:
    """A speed gate on one planner row: G4's bounds, or a family's ``speed_bounds``."""
    sliding_p99, step_max = bounds
    passed = summary.sliding_ms_p99 <= sliding_p99 + _TOLERANCE and summary.step_ms_max <= step_max
    return SpeedVerdict(summary.sliding_ms_p99, summary.step_ms_max, passed)
