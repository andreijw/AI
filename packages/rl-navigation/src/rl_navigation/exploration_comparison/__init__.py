"""The frontier explorer's evaluation harness: a desk tool, not part of the library a robot
imports.

``rows`` names the rows (``E-slam``, ``E-truepose``, ``E-oracle``, ``E-big``, ``E-edge``) and
holds the doubles two of them drive through (``TruePoseSlam``, ``OracleMap``); ``arenas`` the
cases (seeded layouts and the hand-built arenas); ``episodes`` plays one; ``metrics`` scores
episodes, rows and pairs of rows; ``records`` keeps them as JSON; ``report`` writes the Markdown.
``compare_explorer.py`` at the root is its command line.

It imports NumPy, ``sim``, ``mapping`` (with its evaluation desk tool), ``planning``,
``autonomy``, ``slam`` (with ``scan_evaluation``'s ``BIG_ARENA``), ``estimation`` and ``stats``,
never the Gymnasium layer or ``rl_core`` (``tests/test_import_footprint.py``).
"""

from rl_navigation.exploration_comparison.arenas import EDGE_CASES, Case, layout_case
from rl_navigation.exploration_comparison.episodes import run_episode
from rl_navigation.exploration_comparison.metrics import (
    Pairing,
    RowSummary,
    coverage,
    coverage_region,
    map_scores,
    pair,
    summarize,
)
from rl_navigation.exploration_comparison.records import (
    ExplorationRecord,
    Row,
    load_records,
    merge_records,
    save_records,
)
from rl_navigation.exploration_comparison.report import render_report
from rl_navigation.exploration_comparison.rows import (
    ROWS,
    ExplorerRow,
    OracleMap,
    TruePoseSlam,
)
from rl_navigation.mapping.evaluation import SCORE_RESOLUTION
from rl_navigation.sim.streams import ENCODER_STREAM, LAYOUT_STREAM, WORLD_STREAM

__all__ = [
    "EDGE_CASES",
    "ENCODER_STREAM",
    "LAYOUT_STREAM",
    "ROWS",
    "SCORE_RESOLUTION",
    "WORLD_STREAM",
    "Case",
    "ExplorationRecord",
    "ExplorerRow",
    "OracleMap",
    "Pairing",
    "Row",
    "RowSummary",
    "TruePoseSlam",
    "coverage",
    "coverage_region",
    "layout_case",
    "load_records",
    "map_scores",
    "merge_records",
    "pair",
    "render_report",
    "run_episode",
    "save_records",
    "summarize",
]
