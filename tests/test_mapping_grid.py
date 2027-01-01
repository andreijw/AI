"""rl_navigation.mapping.grid: the log-odds occupancy grid and its inverse sensor model.

Hand cases use 1 m cells, a one-beam sensor at the robot's centre and the lidar model, whose two
evidence values are written ``A`` (a hit, logit 0.7) and ``B`` (a miss, logit 0.45).
"""

import hashlib
import math

import numpy as np
import pytest

from rl_navigation.mapping import grid as grid_module
from rl_navigation.mapping.beams import endpoint_visits, sensor_rays, traverse_cells
from rl_navigation.mapping.grid import (
    HC_SR04_LOG_ODDS,
    LIDAR_LOG_ODDS,
    LogOddsModel,
    OccupancyGrid,
)
from rl_navigation.sim import (
    Arena,
    LayoutParams,
    RangeSensor,
    cast_rays,
    clearance,
    generate_layout,
    hc_sr04,
    lidar,
    occupancy_grid,
    usable_readings,
)
from tests.navigation_cases import free_poses, grid_from_mask


def logit(p: float) -> float:
    return math.log(p / (1.0 - p))


A, B = logit(0.7), logit(0.45)
L_MIN, L_MAX = logit(0.12), logit(0.97)
BEAM = RangeSensor(mount_angles=[0.0], min_range=0.05, max_range=10.0)
CENTRE_OF_CELL_0 = np.array([0.5, 0.5, 0.0])


def row_grid(cols: int, sensor: RangeSensor = BEAM, model: LogOddsModel = LIDAR_LOG_ODDS):
    return OccupancyGrid(sensor, (1, cols), 1.0, model)


def test_the_lidar_and_sonar_models_are_the_planned_probabilities():
    np.testing.assert_allclose(
        [LIDAR_LOG_ODDS.l_occ, LIDAR_LOG_ODDS.l_free, LIDAR_LOG_ODDS.l_min, LIDAR_LOG_ODDS.l_max],
        [A, B, L_MIN, L_MAX],
        rtol=1e-15,
    )
    assert HC_SR04_LOG_ODDS.l_occ == pytest.approx(logit(0.6), rel=1e-15)
    assert HC_SR04_LOG_ODDS.l_free == LIDAR_LOG_ODDS.l_free


def test_a_beam_along_a_row_frees_the_cells_before_its_end_and_marks_the_end():
    grid = row_grid(3)
    grid.update(CENTRE_OF_CELL_0, [2.25])
    np.testing.assert_allclose(grid.log_odds, [[B, B, A]], rtol=1e-15)
    np.testing.assert_array_equal(grid.observed, [[True, True, True]])


def test_a_hit_on_a_border_marks_the_cell_behind_it_in_either_direction():
    forward = row_grid(5)
    forward.update(CENTRE_OF_CELL_0, [2.5])
    np.testing.assert_allclose(forward.log_odds, [[B, B, B, A, 0.0]], rtol=1e-15)
    backward = row_grid(5)
    backward.update([4.5, 0.5, math.pi], [2.5])
    np.testing.assert_allclose(backward.log_odds, [[0.0, A, B, B, B]], rtol=1e-15)


@pytest.mark.parametrize("reading", [10.0, np.nan, 0.05, 0.01])
def test_a_reading_without_a_range_changes_nothing(reading):
    """A dropout or 'no echo' (max_range), a driver's NaN and a reading clipped at min_range."""
    grid = row_grid(3)
    grid.update(CENTRE_OF_CELL_0, [reading])
    np.testing.assert_array_equal(grid.log_odds, np.zeros((1, 3)))
    assert not grid.observed.any()


def test_a_scan_lost_entirely_to_dropouts_changes_nothing():
    sensor = lidar(num_beams=8)
    arena = Arena(4.0, 4.0)
    pose = np.array([2.0, 2.0, 0.3])
    readings, _ = sensor.read(arena, pose, np.random.default_rng(3), dropout_prob=1.0)
    grid = OccupancyGrid(sensor, (40, 40), 0.1, LIDAR_LOG_ODDS)
    grid.update(pose, readings)
    assert not grid.observed.any()


def test_a_mixed_scan_updates_only_its_usable_beams():
    sensor = RangeSensor(mount_angles=[0.0, math.pi / 2], min_range=0.05, max_range=10.0)
    grid = OccupancyGrid(sensor, (3, 3), 1.0, LIDAR_LOG_ODDS)
    grid.update(CENTRE_OF_CELL_0, [1.25, 10.0])  # the second beam (up) is a dropout
    np.testing.assert_allclose(grid.log_odds[0], [B, A, 0.0], rtol=1e-15)
    assert not grid.observed[1:].any()


def test_hits_clamp_at_the_upper_bound_and_misses_flip_the_cell_after_eighteen_scans():
    """Cell 2: 4 hits give 4A = 3.389, the 5th clamps at 3.476; then readings of 4.25 cross it:
    after 17 it is 3.476 + 17B = +0.064, after 18 it is -0.137."""
    grid = row_grid(5)
    for _ in range(4):
        grid.update(CENTRE_OF_CELL_0, [2.25])
    assert grid.log_odds[0, 2] == pytest.approx(4 * A, rel=1e-14)
    grid.update(CENTRE_OF_CELL_0, [2.25])
    assert grid.log_odds[0, 2] == L_MAX
    for _ in range(17):
        grid.update(CENTRE_OF_CELL_0, [4.25])
    assert grid.log_odds[0, 2] == pytest.approx(L_MAX + 17 * B, rel=1e-12)
    assert grid.occupied()[0, 2], "17 misses should not yet free a clamped lidar cell"
    grid.update(CENTRE_OF_CELL_0, [4.25])
    assert grid.free()[0, 2], "the 18th miss should free it"


@pytest.mark.parametrize(
    ("model", "hits_to_clamp", "hits_from_floor"),
    [(LIDAR_LOG_ODDS, 5, 3), (HC_SR04_LOG_ODDS, 9, 5)],
)
def test_walked_hit_counts_to_the_ceiling_and_back_from_the_floor(
    model, hits_to_clamp, hits_from_floor
):
    grid = row_grid(5, model=model)
    for _ in range(hits_to_clamp - 1):
        grid.update(CENTRE_OF_CELL_0, [2.25])
    assert grid.log_odds[0, 2] < model.l_max
    grid.update(CENTRE_OF_CELL_0, [2.25])
    assert grid.log_odds[0, 2] == model.l_max

    floor = row_grid(5, model=model)
    for _ in range(10):  # 10 misses reach l_min: 9 give -1.806
        floor.update(CENTRE_OF_CELL_0, [4.25])
    assert floor.log_odds[0, 2] == model.l_min
    for _ in range(hits_from_floor - 1):
        floor.update(CENTRE_OF_CELL_0, [2.25])
    assert floor.log_odds[0, 2] < 0.0
    floor.update(CENTRE_OF_CELL_0, [2.25])
    assert floor.log_odds[0, 2] > 0.0


def test_a_cell_is_updated_once_per_scan_however_many_rays_cross_it():
    """Two beams 0.1 rad apart cross cells 0 and 1 and both end in cell 2: one update each."""
    sensor = RangeSensor(mount_angles=[0.0, 0.1], min_range=0.05, max_range=10.0)
    grid = OccupancyGrid(sensor, (1, 3), 1.0, LIDAR_LOG_ODDS)
    grid.update(CENTRE_OF_CELL_0, [2.25, 2.25])
    np.testing.assert_allclose(grid.log_odds, [[B, B, A]], rtol=1e-15)


def test_a_hit_wins_over_a_miss_in_the_same_scan():
    """One beam ends in cell 2; the other passes through it to cell 4."""
    sensor = RangeSensor(mount_angles=[0.0, 0.1], min_range=0.05, max_range=10.0)
    grid = OccupancyGrid(sensor, (1, 5), 1.0, LIDAR_LOG_ODDS)
    grid.update(CENTRE_OF_CELL_0, [2.25, 4.25])
    np.testing.assert_allclose(grid.log_odds, [[B, B, A, B, A]], rtol=1e-15)


def test_cone_rays_start_at_the_mount_and_share_its_reading():
    """Mount 1 m ahead of the centre: its three rays start at x = 1.5, so cell 0 (the robot's)
    is untouched, and all three end in cell 3."""
    sensor = RangeSensor(
        mount_angles=[0.0],
        cone_width=0.2,
        rays_per_cone=3,
        mount_radius=1.0,
        min_range=0.05,
        max_range=10.0,
    )
    grid = OccupancyGrid(sensor, (1, 5), 1.0, LIDAR_LOG_ODDS)
    grid.update(CENTRE_OF_CELL_0, [2.25])
    np.testing.assert_allclose(grid.log_odds, [[0.0, B, B, A, 0.0]], rtol=1e-15)


def test_a_pose_outside_the_grid_still_maps_the_cells_inside():
    grid = row_grid(3)
    grid.update([-1.5, 0.5, 0.0], [3.25])
    np.testing.assert_allclose(grid.log_odds, [[B, A, 0.0]], rtol=1e-15)


@pytest.mark.parametrize(
    ("pose", "readings", "message"),
    [
        ([0.5, 0.5], [1.0], "pose"),
        ([0.5, np.nan, 0.0], [1.0], "pose"),
        (CENTRE_OF_CELL_0, [1.0, 2.0], "readings"),
        (CENTRE_OF_CELL_0, [], "readings"),
    ],
)
def test_update_rejects_a_bad_pose_or_a_scan_of_the_wrong_length(pose, readings, message):
    with pytest.raises(ValueError, match=message):
        row_grid(3).update(pose, readings)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"shape": (0, 3)}, "shape"),
        ({"shape": (2,)}, "shape"),
        ({"resolution": 0.0}, "resolution"),
        ({"origin": (np.inf, 0.0)}, "origin"),
        ({"log_odds": np.zeros((2, 2))}, "log_odds"),
    ],
)
def test_the_grid_rejects_bad_settings(kwargs, message):
    settings = {"shape": (1, 3), "resolution": 1.0, "origin": (0.0, 0.0)} | kwargs
    with pytest.raises(ValueError, match=message):
        OccupancyGrid(BEAM, model=LIDAR_LOG_ODDS, **settings)


def test_an_initial_map_is_copied_clipped_and_counts_as_observed_where_nonzero():
    start = np.array([[5.0, 0.0, -0.5]])
    grid = OccupancyGrid(BEAM, (1, 3), 1.0, LIDAR_LOG_ODDS, log_odds=start)
    start[0, 1] = 9.0
    np.testing.assert_allclose(grid.log_odds, [[L_MAX, 0.0, -0.5]])
    np.testing.assert_array_equal(grid.observed, [[True, False, True]])


def test_an_initial_map_keeps_a_given_observed_mask_even_where_a_cell_is_at_zero():
    start = np.array([[0.0, 0.0, -0.5]])
    observed = np.array([[True, False, True]])
    grid = OccupancyGrid(BEAM, (1, 3), 1.0, LIDAR_LOG_ODDS, log_odds=start, observed=observed)
    observed[0, 1] = True
    np.testing.assert_array_equal(
        grid.observed, [[True, False, True]], "a copy of the mask: a cell seen at 0 stays seen"
    )


@pytest.mark.parametrize(
    ("observed", "message"),
    [
        (np.array([[True, True]]), "shape"),
        (np.array([[True]]), "shape"),
        (np.array([[1, 0, 1]]), "bool"),
        (np.array([[True, False, False]]), "non-zero"),
        (np.array([[True, False, True]]), "log_odds"),
    ],
    ids=[
        "another shape",
        "a shape that broadcasts",
        "integers",
        "evidence in an unobserved cell",
        "no initial map",
    ],
)
def test_an_observed_mask_must_fit_the_initial_map(observed, message):
    start = None if message == "log_odds" else np.array([[0.0, 0.0, -0.5]])
    with pytest.raises(ValueError, match=message):
        OccupancyGrid(BEAM, (1, 3), 1.0, LIDAR_LOG_ODDS, log_odds=start, observed=observed)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"l_occ": 0.0}, "l_occ"),
        ({"l_free": 0.1}, "l_free"),
        ({"l_min": 0.5}, "l_min"),
        ({"l_max": -0.5}, "l_max"),
    ],
)
def test_the_log_odds_model_rejects_evidence_of_the_wrong_sign(kwargs, message):
    settings = {"l_occ": A, "l_free": B, "l_min": L_MIN, "l_max": L_MAX} | kwargs
    with pytest.raises(ValueError, match=message):
        LogOddsModel(**settings)


@pytest.mark.parametrize("probabilities", [(1.0, 0.45), (0.7, 0.0), (0.4, 0.45), (0.7, 0.6)])
def test_from_probabilities_rejects_probabilities_that_give_no_evidence(probabilities):
    with pytest.raises(ValueError):
        LogOddsModel.from_probabilities(*probabilities)


def test_the_state_is_read_only_and_probabilities_follow_the_log_odds():
    grid = row_grid(3)
    grid.update(CENTRE_OF_CELL_0, [2.25])
    with pytest.raises(ValueError):
        grid.log_odds[0, 0] = 1.0
    with pytest.raises(ValueError):
        grid.observed[0, 0] = False
    np.testing.assert_allclose(grid.probabilities(), [[0.45, 0.45, 0.7]], rtol=1e-12)
    np.testing.assert_array_equal(grid.occupied(), [[False, False, True]])
    np.testing.assert_array_equal(grid.free(), [[True, True, False]])


def first_occupied_ranges(grid: OccupancyGrid, origins, angles) -> np.ndarray:
    """Test-only reference for the traversal: the midpoint of each ray's chord through the first
    occupied cell it crosses inside the grid, ``inf`` if it crosses none."""
    height, width = np.multiply(grid.shape, grid.resolution)
    lengths = np.full(len(origins), math.hypot(height, width))
    visits = traverse_cells(origins, angles, lengths, grid.resolution, grid.shape, grid.origin)
    rows = np.clip(visits.rows, 0, grid.shape[0] - 1)
    cols = np.clip(visits.cols, 0, grid.shape[1] - 1)
    hit = visits.kept & visits.inside & grid.occupied()[rows, cols]
    first = np.argmax(hit, axis=1)
    picked = np.arange(len(origins))
    middle = 0.5 * (visits.t_in[picked, first] + visits.t_out[picked, first])
    return np.where(hit.any(axis=1), middle, np.inf)


@pytest.mark.parametrize("seed", [5, 8])
def test_the_traversal_stops_at_the_surfaces_cast_rays_finds_on_a_rasterised_arena(seed):
    """On a 5 cm grid rasterised from a seeded layout (walls inflated by half a cell), each lidar
    ray from 20 free poses stops at its first occupied cell. That cell is never past the surface
    the simulator's own ray cast meets by more than a cell, and its chord's midpoint lies within
    1/2 + 1/sqrt(2) cells of an obstacle (the cell's centre is within half a cell, the midpoint
    within half a diagonal of it). A ray grazing an inflated wall may stop well before the cast's
    hit, by design, so the ranges themselves are not compared."""
    arena = generate_layout(np.random.default_rng(seed), LayoutParams()).arena
    resolution = 0.05
    sensor = lidar()
    grid = grid_from_mask(
        occupancy_grid(arena, resolution, inflate=resolution / 2), resolution, BEAM
    )
    poses = free_poses(arena, 20, seed=seed + 1, margin=0.2)
    origins = sensor.mount_origins(poses).reshape(-1, 2)
    angles = sensor.ray_angles(poses).reshape(-1)
    expected = cast_rays(arena, origins, angles[:, None])[:, 0]
    found = first_occupied_ranges(grid, origins, angles)
    assert np.isfinite(found).all(), "every ray in a closed arena meets a wall"
    overshoot = found - expected
    assert overshoot.max() <= resolution, (
        f"a ray passed {overshoot.max():.3f} m beyond the surface: the traversal skipped a cell"
    )
    points = origins + found[:, None] * np.column_stack([np.cos(angles), np.sin(angles)])
    gaps = clearance(arena, points)
    assert gaps.max() <= (0.5 + math.sqrt(0.5)) * resolution + 1e-9, (
        f"a ray stopped {gaps.max():.3f} m from every obstacle: not at an occupied cell"
    )


def test_endpoint_visits_and_update_agree_on_one_ray():
    """The grid's update is the traversal's rule scattered to cells: nothing more."""
    origins, angles = np.array([[0.5, 0.5]]), np.array([0.0])
    visits = traverse_cells(origins, angles, np.array([3.25]), 1.0, (1, 5))
    occupied, free = endpoint_visits(visits, np.array([2.25]))
    grid = row_grid(5)
    grid.update(CENTRE_OF_CELL_0, [2.25])
    np.testing.assert_array_equal(grid.occupied()[0], np.isin(np.arange(5), visits.cols[occupied]))
    np.testing.assert_array_equal(grid.free()[0], np.isin(np.arange(5), visits.cols[free]))


# Recorded on 2026-11-20 from develop (9afbfb3) before ``hit_range`` existed, on aarch64: the
# SHA-256 of the log-odds (rounded to 1e-9) and the observed mask after 40 noisy scans of a seeded
# layout, with the observed and occupied counts. Every caller that passes no ``hit_range`` (the
# mapping evaluation, SLAM) must keep building exactly this map.
GOLDEN_MAPS = {
    "lidar": ("59f6d862e5c87287399a71e3f777fec2a7c52313867a07c3a7882420d329df8d", 9421, 656),
    "hc_sr04": ("44c78fdea736ac63d15a0f2ae7d1b6950aef63bbf038b4c6b0608f5d9d3a47ff", 8023, 543),
}


@pytest.mark.parametrize("name", sorted(GOLDEN_MAPS))
def test_the_default_update_builds_the_recorded_map(name):
    make, model = {"lidar": (lidar, LIDAR_LOG_ODDS), "hc_sr04": (hc_sr04, HC_SR04_LOG_ODDS)}[name]
    arena = generate_layout(np.random.default_rng(7), LayoutParams()).arena
    sensor = make()
    grid = OccupancyGrid(sensor, (100, 100), 0.05, model)
    rng = np.random.default_rng(11)
    for pose in free_poses(arena, 40, seed=8):
        readings, _ = sensor.read(arena, pose, rng, noise_std=0.05, dropout_prob=0.1)
        grid.update(pose, readings)
    digest = hashlib.sha256(np.round(grid.log_odds, 9).tobytes())
    digest.update(grid.observed.tobytes())
    found = (digest.hexdigest(), int(grid.observed.sum()), int(grid.occupied().sum()))
    assert found == GOLDEN_MAPS[name]


# hit_range: a reading beyond it is a miss up to it, never a hit (the online planner's map), and
# it frees the cell hit_range falls in when its ray leaves that cell a cell before the reading.


def edge_visit(origin, angle, hit_range, length, shape):
    """The visit a far ray's ``hit_range`` falls in (``endpoint_visits``' occupied one): its cell
    and the distance where the ray leaves it."""
    visits = traverse_cells(np.array([origin]), np.array([angle]), np.array([length]), 1.0, shape)
    occupied, _ = endpoint_visits(visits, np.array([hit_range]))
    i = int(np.flatnonzero(occupied[0])[0])
    return (int(visits.rows[0, i]), int(visits.cols[0, i])), float(visits.t_out[0, i])


@pytest.mark.parametrize(
    ("hit_range", "reading", "expected"),
    [
        # 2.5 is the cell 2/3 border, so the edge cell is cell 3 (behind it), left at 3.5:
        # 3.5 > 4.25 - 1, so it is untouched; 3.5 <= 4.75 - 1, so it is free.
        (2.5, 4.25, [B, B, B, 0.0, 0.0]),
        (2.5, 4.75, [B, B, B, B, 0.0]),
        # 2.25 lies in cell 2, left at 2.5 <= 4.25 - 1: free (before the fix it was untouched).
        (2.25, 4.25, [B, B, B, 0.0, 0.0]),
        # 2.4 is under a cell past 2.25: cells 0 and 1 are still free, cell 2 is untouched.
        (2.25, 2.4, [B, B, 0.0, 0.0, 0.0]),
    ],
)
def test_a_reading_beyond_the_hit_range_marks_no_hit_and_frees_its_edge_cell_a_cell_short_of_it(
    hit_range, reading, expected
):
    """A far reading frees the cells its rays leave by ``hit_range``, as before, and also the
    cell ``hit_range`` falls in when the ray leaves that cell at least a cell before the reading:
    the false hit a nearer reading wrote there is cleared from the same pose."""
    grid = row_grid(5)
    grid.update(CENTRE_OF_CELL_0, [reading], hit_range=hit_range)
    np.testing.assert_allclose(grid.log_odds, [expected], rtol=1e-15)
    np.testing.assert_array_equal(grid.observed, [np.asarray(expected) != 0.0])


@pytest.mark.parametrize(("past", "freed"), [(-0.05, False), (0.0, True), (0.05, True)])
def test_the_edge_cell_is_freed_only_by_a_reading_a_cell_past_where_the_ray_leaves_it(past, freed):
    """hit_range 2.25: the edge cell is cell 2; a reading must reach a resolution (1 m) past the
    ray's exit from it, give or take 5 cm; exactly a cell past it frees it (2.5 and 3.5 are exact
    floats, so the boundary is the rule's ``<=``, not rounding)."""
    (_, col), t_out = edge_visit([0.5, 0.5], 0.0, 2.25, 9.0, (1, 5))
    assert col == 2 and t_out == pytest.approx(2.5)
    grid = row_grid(5)
    grid.update(CENTRE_OF_CELL_0, [t_out + 1.0 + past], hit_range=2.25)
    assert grid.log_odds[0, 2] == (B if freed else 0.0), (
        f"a reading {past:+} m from a cell past the exit should {'' if freed else 'not '}free it"
    )


def test_a_hit_range_on_a_border_makes_the_cell_behind_it_the_edge_and_leaves_the_rest():
    """hit_range 2.5 is where cell 3 is entered: cell 3 is the edge cell and is freed by a 9 m
    reading; cells 4 and 5, entered after it, are untouched."""
    grid = row_grid(6)
    grid.update(CENTRE_OF_CELL_0, [9.0], hit_range=2.5)
    np.testing.assert_allclose(grid.log_odds, [[B, B, B, B, 0.0, 0.0]], rtol=1e-15)


def test_a_diagonal_edge_cell_is_judged_by_where_the_ray_really_leaves_it():
    """From (0.5, 0.45) at 45 degrees, hit_range 2.2 lands in cell (2, 2), entered at 2.192 and
    left at 3.536, more than a cell (1 m) past hit_range: a trace of hit_range + 1 m would cut
    the visit at 3.2. A 4.4 m reading does not reach a cell past the true exit; 4.7 m does."""
    pose = np.array([0.5, 0.45, math.pi / 4])
    cell, t_out = edge_visit(pose[:2], pose[2], 2.2, 9.0, (6, 6))
    assert cell == (2, 2) and t_out == pytest.approx(5.0 / math.sqrt(2.0))
    for reading, freed in ((4.4, False), (4.7, True)):
        assert (t_out <= reading - 1.0) == freed
        grid = OccupancyGrid(BEAM, (6, 6), 1.0, LIDAR_LOG_ODDS)
        grid.update(pose, [reading], hit_range=2.2)
        expected = np.zeros((6, 6))
        expected[[0, 0, 1, 1], [0, 1, 1, 2]] = B
        expected[2, 2] = B if freed else 0.0
        np.testing.assert_allclose(grid.log_odds, expected, rtol=1e-15, err_msg=f"z = {reading}")


def record_traversals(monkeypatch) -> list[tuple[np.ndarray, np.ndarray]]:
    """Record the ``(angles, lengths)`` of each ``traverse_cells`` call the grid makes."""
    traced = []

    def recording(origins, angles, lengths, *args):
        traced.append((np.array(angles), np.array(lengths)))
        return traverse_cells(origins, angles, lengths, *args)

    monkeypatch.setattr(grid_module, "traverse_cells", recording)
    return traced


def traced_rays(traced) -> tuple[np.ndarray, np.ndarray]:
    """Every traced ray's angle and length over all calls, ordered by angle."""
    angles = np.concatenate([angle for angle, _ in traced])
    lengths = np.concatenate([length for _, length in traced])
    order = np.argsort(angles, kind="stable")
    return angles[order], lengths[order]


@pytest.mark.parametrize(
    ("hit_range", "added"),
    [(None, [1.0, 1.0, 1.0]), (1.5, [1.0, 1.0, 2.0])],
    ids=["none", "far-only"],
)
def test_only_a_far_ray_is_traced_a_cell_further(monkeypatch, hit_range, added):
    """Each ray is followed a cell past its reading; a far one a cell more, so its edge visit is
    whole. Callers without ``hit_range`` (mapping evaluation, SLAM) trace exactly as before."""
    traced = record_traversals(monkeypatch)
    sensor = RangeSensor(mount_angles=[0.0, 0.1, 0.2], min_range=0.05, max_range=10.0)
    readings = np.array([0.75, 1.25, 4.25])
    OccupancyGrid(sensor, (5, 5), 1.0, LIDAR_LOG_ODDS).update(
        CENTRE_OF_CELL_0, readings, hit_range=hit_range
    )
    ends = np.minimum(readings, np.inf if hit_range is None else hit_range)
    angles, lengths = traced_rays(traced)
    np.testing.assert_array_equal(angles, [0.0, 0.1, 0.2])
    np.testing.assert_array_equal(lengths, ends + np.array(added))


def test_a_reading_at_the_hit_range_is_still_a_hit():
    grid = row_grid(5)
    grid.update(CENTRE_OF_CELL_0, [2.25], hit_range=2.25)
    np.testing.assert_allclose(grid.log_odds, [[B, B, A, 0.0, 0.0]], rtol=1e-15)


@pytest.mark.parametrize("reading", [10.0, np.nan, 0.05])
def test_a_reading_without_a_range_carves_nothing_under_a_hit_range(reading):
    """A dropout reads max_range: it must not clear the cells in front of a wall it missed."""
    grid = row_grid(3)
    grid.update(CENTRE_OF_CELL_0, [reading], hit_range=1.5)
    assert not grid.observed.any()


def test_a_hit_wins_over_a_far_reading_in_the_same_scan():
    """Two mounts at the same angle: one hits cell 2, the other reads far and clears to 3.5."""
    sensor = RangeSensor(mount_angles=[0.0, 0.0], min_range=0.05, max_range=10.0)
    grid = OccupancyGrid(sensor, (1, 5), 1.0, LIDAR_LOG_ODDS)
    grid.update(CENTRE_OF_CELL_0, [2.25, 4.25], hit_range=3.5)
    np.testing.assert_allclose(grid.log_odds, [[B, B, A, B, 0.0]], rtol=1e-15)


def test_a_hit_wins_over_the_edge_clearing_in_the_same_scan():
    """One mount hits cell 2 at 2.25, where hit_range lands; the other reads 4.25, which frees
    that edge cell on its own (left at 2.5 <= 3.25). The hit wins."""
    sensor = RangeSensor(mount_angles=[0.0, 0.0], min_range=0.05, max_range=10.0)
    grid = OccupancyGrid(sensor, (1, 5), 1.0, LIDAR_LOG_ODDS)
    grid.update(CENTRE_OF_CELL_0, [2.25, 4.25], hit_range=2.25)
    np.testing.assert_allclose(grid.log_odds, [[B, B, A, 0.0, 0.0]], rtol=1e-15)


@pytest.mark.parametrize("make", [lidar, hc_sr04])
def test_no_hit_range_a_max_range_one_and_an_infinite_one_build_the_same_map(make):
    arena = generate_layout(np.random.default_rng(3), LayoutParams()).arena
    sensor = make()
    grids = [OccupancyGrid(sensor, (100, 100), 0.05, HC_SR04_LOG_ODDS) for _ in range(3)]
    rng = np.random.default_rng(4)
    for pose in free_poses(arena, 15, seed=5):
        readings, _ = sensor.read(arena, pose, rng, noise_std=0.05, dropout_prob=0.1)
        for grid, hit_range in zip(grids, (None, sensor.max_range, math.inf), strict=True):
            grid.update(pose, readings, hit_range=hit_range)
    for grid in grids[1:]:
        np.testing.assert_array_equal(grid.log_odds, grids[0].log_odds)
        np.testing.assert_array_equal(grid.observed, grids[0].observed)


@pytest.mark.parametrize("hit_range", [0.05, 0.01, -1.0, np.nan])
def test_a_hit_range_not_beyond_min_range_is_refused(hit_range):
    with pytest.raises(
        ValueError, match=f"hit_range must be above min_range 0.05, got {hit_range}"
    ):
        row_grid(3).update(CENTRE_OF_CELL_0, [2.25], hit_range=hit_range)


# The update traces a long scan's rays in groups of similar length, so a short ray is not padded to
# the longest; the map it builds must be exactly the one a single traversal of every ray builds.


def one_pass_update(grid: OccupancyGrid, log_odds, observed, pose, readings, hit_range=None):
    """Test-only reference for ``OccupancyGrid.update``: every usable ray of the scan traced in one
    call, the scan's occupied and free cells taken over all rays (occupied wins), then added and
    clamped. Returns the new log-odds and observed mask; the inputs are not changed. It is develop's
    single-call update (2027-01-01), kept as the oracle of the bucketing: a change to the edge or
    far rule is made here too."""
    sensor, resolution, model = grid.sensor, grid.resolution, grid.model
    z = np.repeat(np.asarray(readings, dtype=np.float64), sensor.rays_per_cone)
    usable = usable_readings(z, sensor)
    if not usable.any():
        return log_odds.copy(), observed.copy()
    origins, angles = sensor_rays(sensor, np.asarray(pose, dtype=np.float64)[None])
    reading = z[usable]
    far = np.zeros(len(reading), dtype=bool) if hit_range is None else reading > hit_range
    ends = reading if hit_range is None else np.minimum(reading, hit_range)
    visits = traverse_cells(
        origins[usable],
        angles[usable],
        ends + resolution * (1.0 + far),
        resolution,
        grid.shape,
        grid.origin,
    )
    hits, misses = endpoint_visits(visits, ends)
    misses |= hits & far[:, None] & (visits.t_out <= reading[:, None] - resolution)
    hits[far] = False
    occupied = np.zeros(grid.shape, dtype=bool)
    occupied[visits.rows[hits], visits.cols[hits]] = True
    free = np.zeros(grid.shape, dtype=bool)
    free[visits.rows[misses], visits.cols[misses]] = True
    free &= ~occupied
    updated = log_odds + (model.l_occ * occupied + model.l_free * free)
    return np.clip(updated, model.l_min, model.l_max), observed | occupied | free


def random_scans(seed: int, use_hit_range: bool):
    """A seeded grid and 6 scans ``(pose, readings, hit_range)`` of random rays: up to ~480 rays
    (159 of the 240 scans of seeds 0 to 19 long enough to be traced in buckets, the rest in one
    call), mounts at random angles and along the grid's
    axes, cones, an offset mount, poses inside the grid, outside it and on its lines; readings near
    zero, far, beyond ``max_range``, NaN, and scans with only one or two usable rays."""
    rng = np.random.default_rng(seed)
    resolution = float(rng.choice([1.0, 0.25, 0.05]))
    shape = (int(rng.integers(3, 40)), int(rng.integers(3, 40)))
    origin = (float(rng.choice([0.0, -2.5, 1.75])) * resolution, float(rng.choice([0.0, 3.0])))
    size = max(shape) * resolution
    long_scan = rng.random() < 0.75  # a long scan is traced in buckets, a short one in one call
    mounts = int(rng.integers(96, 160)) if long_scan else int(rng.integers(1, 43))
    mount_angles = rng.uniform(-math.pi, math.pi, mounts)
    on_axis = rng.random(mounts) < 0.3
    mount_angles[on_axis] = rng.choice([0.0, math.pi / 2, math.pi, -math.pi / 2], on_axis.sum())
    sensor = RangeSensor(
        mount_angles=mount_angles,
        cone_width=float(rng.choice([0.0, 0.2])),
        rays_per_cone=int(rng.integers(2, 4)) if long_scan else int(rng.integers(1, 4)),
        mount_radius=float(rng.choice([0.0, 0.1 * size])),
        min_range=float(rng.choice([0.0, 0.02 * size])),
        max_range=1.5 * size,
    )
    grid = OccupancyGrid(sensor, shape, resolution, LIDAR_LOG_ODDS, origin=origin)
    low, high = sensor.min_range, sensor.max_range
    scans = []
    for _ in range(6):
        where = rng.integers(3)
        if where == 0:  # inside the grid
            xy = np.array(origin) + rng.uniform(0.0, 1.0, 2) * np.array(shape[::-1]) * resolution
        elif where == 1:  # anywhere, mostly outside it
            xy = np.array(origin) + rng.uniform(-1.0, 2.0, 2) * size
        else:  # on a grid line, so axis rays run along one
            xy = np.array(origin) + rng.integers(0, min(shape), 2) * resolution
        theta = rng.uniform(-math.pi, math.pi) if where < 2 else float(rng.choice([0.0, math.pi]))
        readings = rng.uniform(low, 1.1 * high, mounts)
        kind = rng.random(mounts)
        readings[kind < 0.1] = np.nan
        readings[(kind >= 0.1) & (kind < 0.15)] = high
        readings[(kind >= 0.15) & (kind < 0.25)] = np.nextafter(low, math.inf)  # near zero
        if rng.random() < 0.2:  # at most two usable rays
            readings[rng.permutation(mounts)[2:]] = np.nan
        hit_range = low + rng.uniform(0.05, 1.0) * (high - low) if use_hit_range else None
        scans.append((np.array([*xy, theta]), readings, hit_range))
    return grid, scans


@pytest.mark.parametrize("use_hit_range", [False, True], ids=["no-hit-range", "hit-range"])
@pytest.mark.parametrize("seed", range(20))
def test_the_update_builds_exactly_the_map_of_a_single_traversal_of_every_ray(seed, use_hit_range):
    grid, scans = random_scans(seed, use_hit_range)
    log_odds, observed = np.zeros(grid.shape), np.zeros(grid.shape, dtype=bool)
    for step, (pose, readings, hit_range) in enumerate(scans):
        log_odds, observed = one_pass_update(grid, log_odds, observed, pose, readings, hit_range)
        grid.update(pose, readings, hit_range=hit_range)
        np.testing.assert_array_equal(
            grid.log_odds,
            log_odds,
            err_msg=f"scan {step}: the log-odds should be bit for bit the single-traversal map's",
        )
        np.testing.assert_array_equal(
            grid.observed,
            observed,
            err_msg=f"scan {step}: the observed cells should be the single-traversal map's",
        )


@pytest.mark.parametrize(
    ("hit_range", "expected"),
    [(None, [B, B, A, A, A]), (3.5, [B, B, A, A, 0.0])],
    ids=["no-hit-range", "hit-range"],
)
def test_a_hit_wins_over_a_miss_of_a_ray_of_very_different_length(hit_range, expected):
    """150 beams along the row from cell 0: the shortest (2.25) hits cell 2, 148 hit cell 3
    (3.25) and the longest (4.25) crosses both. However the rays are grouped by length, the
    shortest and the longest are in different groups, and the hits still win over its misses.
    With hit_range 3.5 the longest is far: it frees cells 0 to 3 and marks no hit, and its edge
    cell (cell 4, entered at 3.5) is left at 4.5, not a cell short of 4.25, so it is untouched."""
    sensor = RangeSensor(mount_angles=[0.0] * 150, min_range=0.05, max_range=10.0)
    grid = OccupancyGrid(sensor, (1, 5), 1.0, LIDAR_LOG_ODDS)
    readings = np.full(150, 3.25)
    readings[[40, 97]] = 4.25, 2.25
    grid.update(CENTRE_OF_CELL_0, readings, hit_range=hit_range)
    np.testing.assert_allclose(grid.log_odds, [expected], rtol=1e-15)
    reference, _ = one_pass_update(
        grid, np.zeros((1, 5)), np.zeros((1, 5), dtype=bool), CENTRE_OF_CELL_0, readings, hit_range
    )
    np.testing.assert_array_equal(grid.log_odds, reference)


def test_a_short_ray_is_not_traced_as_far_as_the_longest_ray_of_the_scan(monkeypatch):
    """The traversal pads every ray of a call to the call's longest, so the update traces a
    360-ray scan in groups of similar length: each usable ray exactly once, a cell past its
    reading, and the shortest in a call that reaches well short of the scan's longest ray (a
    single call for the scan would follow the 0.5 m reading's ray for 9.5 m)."""
    traced = record_traversals(monkeypatch)
    mount_angles = np.linspace(-math.pi, math.pi, 360, endpoint=False)
    sensor = RangeSensor(mount_angles=mount_angles, min_range=0.05, max_range=10.0)
    readings = np.linspace(0.5, 9.0, 360)
    OccupancyGrid(sensor, (40, 40), 0.5, LIDAR_LOG_ODDS).update([10.0, 10.0, 0.0], readings)
    angles, lengths = traced_rays(traced)
    np.testing.assert_array_equal(angles, mount_angles, err_msg="each ray traced exactly once")
    np.testing.assert_array_equal(lengths, readings + 0.5)
    shortest = next((length for _, length in traced if 1.0 in length), None)
    assert shortest is not None, "the 1.0 m ray should have been traced"
    assert shortest.max() <= 0.5 * lengths.max(), (
        f"the 0.5 m reading's ray was traced in a call reaching {shortest.max()} m, as far as "
        f"the scan's longest ray ({lengths.max()} m): short rays should be traced apart"
    )


@pytest.mark.parametrize("make", [hc_sr04, lidar], ids=["hc_sr04-25-rays", "lidar-64-rays"])
def test_a_scan_of_few_rays_is_traced_in_one_call(monkeypatch, make):
    """Each traversal call costs about as much as a short scan's padding, so a sonar's 25 rays or
    the 64-beam lidar's are traced together, as before the grouping (grouped, they mapped 1.6 to
    2.3 times slower)."""
    traced = record_traversals(monkeypatch)
    sensor = make()
    arena = generate_layout(np.random.default_rng(3), LayoutParams()).arena
    pose = free_poses(arena, 1, seed=5)[0]
    readings, _ = sensor.read(arena, pose, np.random.default_rng(4), noise_std=0.05)
    OccupancyGrid(sensor, (100, 100), 0.05, LIDAR_LOG_ODDS).update(pose, readings)
    rays = sensor.num_readings * sensor.rays_per_cone
    assert len(traced) == 1, f"a {rays}-ray scan should be traced in one call, not {len(traced)}"
