"""The desk harness that plays the planner and trained policies on the same seeded layouts.

``controllers`` (a :class:`Policy` protocol, :class:`PolicyController`, :class:`PlannerController`
on the true or an online map, and the table that makes each planner row's controller),
``slam_controller`` (:class:`SlamController`, the ``S`` rows: the robot-side loop of
``rl_navigation.autonomy`` on SLAM's own pose and map, fed from the observation alone), ``episodes`` (:func:`play` gives an :class:`EpisodeRecord`),
``metrics`` (Wilson intervals, SPL, medians on common successes, the exact McNemar test, the
registered gates of each planner family), ``records`` (JSON) and ``report`` (Markdown).

It imports the Gymnasium layer (``rl_navigation.gym_env``), ``planning``, ``mapping`` and ``sim``,
and for the SLAM rows ``autonomy`` with the ``slam`` and ``estimation`` cores under it, never
``rl_core``: ``compare_planner.py`` at the repository root loads configs and checkpoints and
sweeps the sensor settings. ``rl_navigation.planning`` never imports this package.
"""

from rl_navigation.planning_comparison.controllers import (
    CONTROLLER_FACTORIES,
    MAP_SOURCES,
    PLANNER_ROWS,
    POLICY_SENSOR,
    RESOLUTION,
    SENSOR_PRESETS,
    Controller,
    PlannerController,
    PlannerRow,
    Policy,
    PolicyController,
    SensorPreset,
    navigation_env,
    planner_family,
)
from rl_navigation.planning_comparison.episodes import EpisodeRecord, play, shortest_length
from rl_navigation.planning_comparison.metrics import (
    DIVERGENCE_M,
    G4_SCOPE,
    G4_SCOPES,
    GATE_SETS,
    GATES,
    REPLAN_PERIOD,
    CommonSuccesses,
    Gate,
    GateSet,
    GateVerdict,
    McNemar,
    RowSummary,
    SpeedVerdict,
    common_successes,
    gate_verdicts,
    mcnemar,
    sliding_means,
    speed_verdict,
    spl,
    summarize,
)
from rl_navigation.planning_comparison.records import Row, load_records, merge_records, save_records
from rl_navigation.planning_comparison.report import render_report
from rl_navigation.planning_comparison.slam_controller import SlamController

__all__ = [
    "CONTROLLER_FACTORIES",
    "DIVERGENCE_M",
    "G4_SCOPE",
    "G4_SCOPES",
    "GATES",
    "GATE_SETS",
    "MAP_SOURCES",
    "PLANNER_ROWS",
    "POLICY_SENSOR",
    "REPLAN_PERIOD",
    "RESOLUTION",
    "SENSOR_PRESETS",
    "CommonSuccesses",
    "Controller",
    "EpisodeRecord",
    "Gate",
    "GateSet",
    "GateVerdict",
    "McNemar",
    "PlannerController",
    "PlannerRow",
    "Policy",
    "PolicyController",
    "Row",
    "RowSummary",
    "SensorPreset",
    "SlamController",
    "SpeedVerdict",
    "common_successes",
    "gate_verdicts",
    "load_records",
    "mcnemar",
    "merge_records",
    "navigation_env",
    "planner_family",
    "play",
    "render_report",
    "save_records",
    "shortest_length",
    "sliding_means",
    "speed_verdict",
    "spl",
    "summarize",
]
