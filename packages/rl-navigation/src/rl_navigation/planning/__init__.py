"""Path planning for the robot: A* on its configuration-space grid, smoothing, a pure-pursuit
follower, a replanning navigator, the reachable frontiers, and an explorer that drives to them.

``grid`` (``PlanningGrid`` from the true map or a built one, inflated by the robot's radius and a
margin; ``from_subcells`` and ``block_view``, a finer grid on the planner's cells; ``reachable``;
``base_inflation``; ``escape_bubble`` and ``cell_distances``), ``astar``
(``astar``, ``GridPath``, ``octile_distance``), ``smoothing`` (``shortcut``, ``segment_free``,
``segments_free``, ``polyline_free``, ``polyline_length``), ``follower`` (``PurePursuit``,
``FollowerParams``, ``Command``, and the navigation environment's action mappings
``continuous_action`` and ``safe_discrete_action``), ``navigator`` (``Navigator``,
``NavigatorParams``, the maps ``TrueMap``, ``OnlineMap`` and ``OccupancyMap``,
``PLANNING_RESOLUTION``, the planner's cell, and ``planning_resolution_for``, the cell a grid is
planned on, and
``TUNED_SETTINGS``, the margin and turn-in-place tuned per action kind, and ``tuned_params``,
the settings they give a robot) and ``frontiers``
(``find_frontiers``, ``Frontier`` and ``FrontierParams``: where seen free space meets the
unknown, for exploration; its steps are importable from the module) and ``explorer``
(``FrontierExplorer`` and ``ExplorerParams``: which frontier a navigator drives to, the
blacklist and the stop rule) import NumPy,
``rl_navigation.sim`` and ``rl_navigation.mapping`` only, so the planner runs on the robot: a layer
above the mapper, never importing the estimators, SLAM, the Gymnasium layer or a desk tool (the
comparison harness, ``rl_navigation.planning_comparison``, imports this package, not the other
way round).
"""

from rl_navigation.planning.astar import GridPath, astar, octile_distance
from rl_navigation.planning.explorer import ExplorerParams, FrontierExplorer
from rl_navigation.planning.follower import (
    Command,
    FollowerParams,
    PurePursuit,
    continuous_action,
    safe_discrete_action,
)
from rl_navigation.planning.frontiers import Frontier, FrontierParams, find_frontiers
from rl_navigation.planning.grid import (
    Cell,
    PlanningGrid,
    base_inflation,
    block_view,
    cell_distances,
    escape_bubble,
    from_arena,
    from_occupied,
    from_subcells,
    inflation_offsets,
    reachable,
)
from rl_navigation.planning.navigator import (
    DEFAULT_MAP_RANGE,
    NO_PATH,
    PLANNING_RESOLUTION,
    TUNED_SETTINGS,
    Navigator,
    NavigatorParams,
    OccupancyMap,
    OnlineMap,
    PlannerSettings,
    PlanningMap,
    TrueMap,
    planning_resolution_for,
    tuned_params,
)
from rl_navigation.planning.smoothing import (
    polyline_free,
    polyline_length,
    segment_free,
    segments_free,
    shortcut,
)

__all__ = [
    "DEFAULT_MAP_RANGE",
    "NO_PATH",
    "PLANNING_RESOLUTION",
    "TUNED_SETTINGS",
    "tuned_params",
    "planning_resolution_for",
    "PlannerSettings",
    "Cell",
    "Command",
    "ExplorerParams",
    "Frontier",
    "FrontierExplorer",
    "FrontierParams",
    "FollowerParams",
    "Navigator",
    "NavigatorParams",
    "OccupancyMap",
    "OnlineMap",
    "PlanningMap",
    "PurePursuit",
    "TrueMap",
    "continuous_action",
    "safe_discrete_action",
    "GridPath",
    "PlanningGrid",
    "astar",
    "base_inflation",
    "block_view",
    "cell_distances",
    "escape_bubble",
    "find_frontiers",
    "from_arena",
    "from_occupied",
    "from_subcells",
    "inflation_offsets",
    "octile_distance",
    "polyline_free",
    "polyline_length",
    "reachable",
    "segment_free",
    "segments_free",
    "shortcut",
]
