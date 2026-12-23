"""Occupancy-grid mapping for the robot: a log-odds grid built from range scans at known poses.

The core (``beams``: the cells a ray crosses and which a reading marks; ``grid``:
``OccupancyGrid`` and its log-odds models; ``fields``: the distance field of a grid, sampled
bilinearly; ``likelihood_field``: a frozen grid as a particle filter's map; ``saved_map``: a grid
saved to a ``.npz`` file and loaded in a later session) imports only NumPy and
``rl_navigation.sim``, so it runs on the robot beside the estimators, a peer of
``rl_navigation.estimation`` rather than a layer over it. ``evaluation``, the seeded runs scored
against the true map, is a desk tool this package does not import.
"""

from rl_navigation.mapping.beams import (
    TRAVERSE_TOLERANCE,
    CellVisits,
    beam_endpoints,
    endpoint_visits,
    require_single_rays,
    scan_endpoints,
    sensor_rays,
    traverse_cells,
)
from rl_navigation.mapping.fields import DistanceField, FieldSample, distance_field
from rl_navigation.mapping.grid import (
    HC_SR04_LOG_ODDS,
    LIDAR_LOG_ODDS,
    LogOddsModel,
    OccupancyGrid,
    grid_window,
)
from rl_navigation.mapping.likelihood_field import REACH_SIGMAS, FrozenGridMap, field_reach
from rl_navigation.mapping.saved_map import (
    MAP_FORMAT,
    MAP_FORMAT_VERSION,
    MAX_CELLS,
    MAX_META_CHARS,
    MAX_NAME_LENGTH,
    MAX_PLACES,
    MapFileError,
    SavedMap,
)

__all__ = [
    "HC_SR04_LOG_ODDS",
    "LIDAR_LOG_ODDS",
    "MAP_FORMAT",
    "MAP_FORMAT_VERSION",
    "MAX_CELLS",
    "MAX_META_CHARS",
    "MAX_NAME_LENGTH",
    "MAX_PLACES",
    "REACH_SIGMAS",
    "TRAVERSE_TOLERANCE",
    "CellVisits",
    "DistanceField",
    "FieldSample",
    "FrozenGridMap",
    "LogOddsModel",
    "MapFileError",
    "OccupancyGrid",
    "SavedMap",
    "beam_endpoints",
    "distance_field",
    "endpoint_visits",
    "field_reach",
    "grid_window",
    "require_single_rays",
    "scan_endpoints",
    "sensor_rays",
    "traverse_cells",
]
