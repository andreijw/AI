"""An exploration episode's record, and the rows as one JSON file, so that a run split into jobs
is reported together.

A file holds a format number, a header (``(name, value)`` lines for the report: the seeds, the
commit and working tree, the settings, the load average) and the rows, each with its episodes'
:class:`ExplorationRecord` fields. :func:`merge_records` joins the files of one run's jobs.
"""

import dataclasses
import json
import math
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

FORMAT = 1
Header = list[tuple[str, str]]
#: The navigation environment's control period, in seconds: an episode's time is its steps times
#: this.
DT = 0.1
#: Coverage below which a completed episode stopped early.
PREMATURE = 0.9


@dataclass(frozen=True)
class ExplorationRecord:
    """One episode.

    Attributes:
        seed: The layout's seed (the case's index for the hand-built arenas).
        case: The case's name.
        status: The explorer's status at the end: ``"complete"``, ``"timeout"`` or ``"lost"``,
            or ``"collision"`` when the robot hit something.
        steps: Steps the robot drove (a collision's included; the call that stops drives none).
        distance: The true path's length, in metres.
        collided: Whether a move collided (the episode ends there).
        least_clearance: The least distance from the robot's centre to an obstacle, in metres,
            over the steps outside a squeeze.
        coverage: The share of the region known free at the end (``metrics``).
        coverage_times: Seconds to 90, 95 and 99 % coverage, NaN when never reached.
        occupied_precision, free_precision, surface_recall, cell_accuracy: The final map's
            figures (``metrics.map_scores``).
        switches: The explorer's switches between clusters.
        blacklisted: The targets it blacklisted.
        evaluations: The evaluations (frontier searches) it ran.
        step_ms: Each step's time in the robot's code, in milliseconds.
        evaluation_step_ms: The times of the steps that ran an evaluation.
        position_rmse: The estimate's position RMSE over the steps, in metres.
        lost: Whether the SLAM loop halted as lost.
        squeezed_steps: Steps driven in a squeeze: on a plan at the robot's radius alone, or in
            the inflation band since one
            (:attr:`~rl_navigation.planning.navigator.Navigator.squeezing`).
        squeezed_clearance: ``least_clearance`` over those steps, NaN without one.
        never_seen, seen_not_free: What coverage misses, as shares of the region: the cells
            never observed, and those observed but not free (``metrics.map_scores``); NaN in a
            record written before they were.
    """

    seed: int
    case: str
    status: str
    steps: int
    distance: float
    collided: bool
    least_clearance: float
    coverage: float
    coverage_times: tuple[float, float, float]
    occupied_precision: float
    free_precision: float
    surface_recall: float
    cell_accuracy: float
    switches: int
    blacklisted: int
    evaluations: int
    step_ms: tuple[float, ...]
    evaluation_step_ms: tuple[float, ...]
    position_rmse: float
    lost: bool
    squeezed_steps: int = 0
    squeezed_clearance: float = math.nan
    never_seen: float = math.nan
    seen_not_free: float = math.nan

    @property
    def time(self) -> float:
        """Seconds to the end: ``steps * DT``."""
        return self.steps * DT

    @property
    def complete(self) -> bool:
        return self.status == "complete"

    @property
    def premature(self) -> bool:
        """Complete below 90 % coverage."""
        return self.complete and not self.coverage >= PREMATURE


@dataclass(frozen=True)
class Row:
    """One row's episodes, in seed order."""

    name: str
    episodes: tuple[ExplorationRecord, ...]

    @property
    def seeds(self) -> list[int]:
        return [r.seed for r in self.episodes]


_TUPLES = ("coverage_times", "step_ms", "evaluation_step_ms")


def _nan_safe(value: Any) -> Any:
    """JSON has no NaN: write it as None, read None back as NaN."""
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, list | tuple):
        return [_nan_safe(v) for v in value]
    return value


def _record(data: dict[str, Any]) -> ExplorationRecord:
    def read(value: Any) -> Any:
        if value is None:
            return math.nan
        if isinstance(value, list):
            return tuple(read(v) for v in value)
        return value

    return ExplorationRecord(**{key: read(value) for key, value in data.items()})


def save_records(path: Path | str, rows: Sequence[Row], header: Sequence[tuple[str, str]]) -> None:
    """Write ``rows`` and ``header`` to ``path``, creating its folder; written beside it and moved
    into place, so a run killed while saving keeps the rows saved before."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    data = {
        "format": FORMAT,
        "header": [list(line) for line in header],
        "rows": [
            {
                "name": row.name,
                "episodes": [
                    {k: _nan_safe(v) for k, v in dataclasses.asdict(e).items()}
                    for e in row.episodes
                ],
            }
            for row in rows
        ],
    }
    partial = f"{path}.partial"
    with open(partial, "w", encoding="utf-8") as f:
        json.dump(data, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(partial, path)


def load_records(path: Path | str) -> tuple[list[Row], Header]:
    """The rows and header :func:`save_records` wrote.

    Raises:
        ValueError: A file of another format.
    """
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if data.get("format") != FORMAT:
        raise ValueError(f"{path}: records format {data.get('format')!r}, expected {FORMAT}")
    rows = [Row(r["name"], tuple(_record(e) for e in r["episodes"])) for r in data["rows"]]
    return rows, [(name, value) for name, value in data["header"]]


def merge_records(paths: Sequence[Path | str]) -> tuple[list[Row], Header]:
    """The rows of every file in order, and their header lines, each once.

    Raises:
        ValueError: Rows of the standard layouts played on different seeds, or a row in two
            files.
    """
    rows: list[Row] = []
    header: Header = []
    for path in paths:
        more, lines = load_records(path)
        rows += more
        header += [line for line in lines if line not in header]
    names = [row.name for row in rows]
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise ValueError(f"a row is in the records twice: {repeated[0]}")
    layouts = {
        tuple(row.seeds) for row in rows if row.episodes and "layout" in row.episodes[0].case
    }
    if len(layouts) > 1:
        raise ValueError("the records were played on different seeds: merge one run's jobs only")
    return rows, header
