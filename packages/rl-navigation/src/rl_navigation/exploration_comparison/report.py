"""The exploration comparison's report, in Markdown: the run's header, one line per row
(:func:`~rl_navigation.exploration_comparison.metrics.summarize`), ``E-slam`` paired with each
reference on the same layouts (:func:`~rl_navigation.exploration_comparison.metrics.pair`), and
the hand-built arenas case by case."""

import math
from collections.abc import Sequence

from rl_navigation.exploration_comparison.metrics import PERIOD, pair, summarize
from rl_navigation.exploration_comparison.records import Row
from rl_navigation.exploration_comparison.rows import ROWS

_REFERENCES = ("E-truepose", "E-oracle")


def _n(value: float, digits: int = 3) -> str:
    return "n/a" if math.isnan(value) else f"{value:.{digits}f}"


def _interval(interval: tuple[float, float]) -> str:
    return f"{100 * interval[0]:.1f} to {100 * interval[1]:.1f}"


def _rows_table(rows: Sequence[Row]) -> list[str]:
    lines = [
        "| Row | Episodes | Complete | Wilson 95 % (%) | Collisions | Least clearance (m) "
        "| Episodes that squeezed | Least clearance in a squeeze (m) "
        "| Coverage median / p5 / min | Occupied precision mean / min | Free precision mean "
        "| Surface recall mean / min | Uncovered never seen / seen not free mean "
        "| Distance median (m) | Time median (s) | Timeouts | Lost "
        "| Premature | Switches mean | Blacklisted | Position RMSE mean (m) "
        f"| Sliding {PERIOD}-step p99 (ms) | Worst step (ms) | Evaluation step median (ms) |",
        "| :--- |" + " ---: |" * 23,
    ]
    for row in rows:
        s = summarize(row.episodes)
        lines.append(
            f"| {row.name} | {s.episodes} | {s.complete} | {_interval(s.complete_interval)} "
            f"| {s.collisions} | {_n(s.least_clearance)} "
            f"| {s.squeezed} | {_n(s.squeezed_clearance)} "
            f"| {_n(s.coverage_median)} / {_n(s.coverage_p5)} / {_n(s.coverage_min)} "
            f"| {_n(s.occupied_precision_mean)} / {_n(s.occupied_precision_min)} "
            f"| {_n(s.free_precision_mean)} "
            f"| {_n(s.surface_recall_mean)} / {_n(s.surface_recall_min)} "
            f"| {_n(s.never_seen_mean, 4)} / {_n(s.seen_not_free_mean, 4)} "
            f"| {_n(s.distance_median, 1)} | {_n(s.time_median, 1)} | {s.timeouts} | {s.lost} "
            f"| {s.premature} | {_n(s.switches_mean, 2)} | {s.blacklisted} "
            f"| {_n(s.position_rmse_mean, 4)} | {_n(s.step_p99_ms, 2)} | {_n(s.worst_step_ms, 1)} "
            f"| {_n(s.evaluation_step_ms, 2)} |"
        )
    return lines


def _pairings(rows: Sequence[Row]) -> list[str]:
    named = {row.name: row for row in rows}
    if "E-slam" not in named:
        return []
    lines = []
    for reference in _REFERENCES:
        if reference not in named:
            continue
        p = pair(named["E-slam"].episodes, named[reference].episodes)
        lines += [
            "",
            f"### E-slam against {reference}",
            "",
            f"On the {p.both} layouts both completed, E-slam's median ratio of distance "
            f"{_n(p.distance_ratio)} and of time {_n(p.time_ratio)}; it finished first on "
            f"{p.first_faster} and later on {p.second_faster} (one-sided sign test that it is "
            f"the slower, p {_n(p.faster_p, 4)}). Completed by E-slam only: {p.first_only}; by "
            f"{reference} only: {p.second_only} (exact McNemar p {_n(p.mcnemar_p, 4)}).",
        ]
    return lines


def _edge_table(rows: Sequence[Row]) -> list[str]:
    edge = [row for row in rows if row.name in ROWS and ROWS[row.name].family == "edge"]
    lines = []
    for row in edge:
        lines += [
            "",
            f"### {row.name}: the hand-built arenas (reported only)",
            "",
            "| Case | Status | Time (s) | Distance (m) | Coverage | Occupied precision "
            "| Switches | Blacklisted |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        lines += [
            f"| {e.case} | {e.status} | {e.time:.1f} | {e.distance:.1f} | {_n(e.coverage)} "
            f"| {_n(e.occupied_precision)} | {e.switches} | {e.blacklisted} |"
            for e in row.episodes
        ]
    return lines


def render_report(rows: Sequence[Row], *, title: str, header: Sequence[tuple[str, str]]) -> str:
    """The report of ``rows`` under ``title``, with ``header``'s lines first; the paragraph on the
    rows only when some of them are in :data:`ROWS`."""
    lines = [f"# {title}", ""]
    lines += [f"- {name}: {value}" for name, value in header]
    known = [row for row in rows if row.name in ROWS]
    if known:
        lines += [
            "",
            "Rows: "
            + "; ".join(
                f"{row.name}, {ROWS[row.name].description}"
                + ("" if ROWS[row.name].gated else " (reported only)")
                for row in known
            )
            + ". The references are not an optimal tour (finding one is NP-hard): they bound what "
            "the explorer loses to SLAM (E-truepose) and to the map it builds (E-oracle). E-oracle "
            "runs without the last resort, which squeezes through gaps the robot's own map draws "
            "too narrow.",
        ]
    lines += [
        "",
        "## Rows",
        "",
        *_rows_table(rows),
    ]
    paired = _pairings(rows)
    if paired:
        lines += ["", "## Pairings", *paired]
    lines += _edge_table(rows)
    return "\n".join(lines) + "\n"
