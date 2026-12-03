"""A frozen occupancy grid as a particle filter's map: the likelihood field's residuals by hand,
strict ``free`` against lenient ``passable``, unknown space, surfaces on and between cell borders,
and MCL tracking on a grid built from scans.

The grid used by hand is 2 x 2 m of 5 cm cells at the origin: observed free left of x = 1.5, one
column of occupied cells (centres at x = 1.525) and unknown space beyond it."""

import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import rl_navigation.estimation as estimation
import rl_navigation.mapping.beams as beams_module
from rl_navigation.estimation import MclLocalizer, MclSettings
from rl_navigation.mapping import LIDAR_LOG_ODDS, OccupancyGrid
from rl_navigation.mapping.fields import DistanceField
from rl_navigation.sim import Arena, WheelOdometry, hc_sr04, lidar

RES = 0.05
WALL_X = 1.525  # centre of the occupied column 30
REACH = 0.3
SENSOR = lidar(num_beams=4)  # beams at 0, 90, 180 and 270 degrees


def _grid(sensor=SENSOR):
    log_odds = np.zeros((40, 40))
    log_odds[:, :30] = LIDAR_LOG_ODDS.l_min
    log_odds[:, 30] = LIDAR_LOG_ODDS.l_max
    return OccupancyGrid(sensor, (40, 40), RES, LIDAR_LOG_ODDS, log_odds=log_odds)


def _frozen(grid=None, reach=REACH):
    from rl_navigation.mapping.likelihood_field import FrozenGridMap

    return FrozenGridMap.from_grid(_grid() if grid is None else grid, reach=reach)


# scan_endpoints moved down, and the field's value-only sampler ----------------------------------


def test_scan_endpoints_live_in_the_mapping_core_and_slam_re_exports_them():
    from rl_navigation import slam
    from rl_navigation.slam import scan_matching

    assert slam.scan_endpoints is beams_module.scan_endpoints
    assert scan_matching.scan_endpoints is beams_module.scan_endpoints


def test_beam_endpoints_by_hand():
    """Beams 0 and 1 (0 and 90 degrees) reading 2 m and 0.5 m end at (2, 0) and (0, 0.5) in the
    robot's frame."""
    points = beams_module.beam_endpoints(SENSOR, np.array([2.0, 0.5]), np.array([0, 1]))
    np.testing.assert_allclose(points, [[2.0, 0.0], [0.0, 0.5]], atol=1e-15)


def test_values_at_is_samples_values_alone():
    rng = np.random.default_rng(0)
    occupied = rng.random((30, 20)) < 0.05
    field = DistanceField.from_occupied(occupied, 0.1, 0.4, origin=(-0.3, 0.2))
    points = rng.uniform([-0.6, -0.1], [2.0, 3.5], (500, 2))  # some outside the lattice
    np.testing.assert_array_equal(
        field.values_at(points),
        field.sample(points).values,
        err_msg="values_at should give sample's values bit for bit, clamp outside included",
    )


# Residuals --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("reading", "residual", "why"),
    [
        (1.0, 0.0, "an end point on the occupied cells' centres is explained exactly"),
        (0.9, 0.1, "two cells short of the wall"),
        (1.05, 0.05, "just past the wall, in unknown space: the wall's distance, not unexplained"),
        (1.4, REACH, "far into unknown space: the clamp, unexplained"),
        (1.5, REACH, "off the grid: the clamp, unexplained"),
    ],
)
def test_residual_is_the_fields_distance_at_the_end_point(reading, residual, why):
    """From (0.525, 1.0) facing +x, beam 0 ends at x = 0.525 + reading."""
    frozen = _frozen()
    residuals = frozen.beam_residuals(
        np.array([[0.525, 1.0, 0.0]]), np.array([reading]), np.array([0])
    )
    assert residuals.shape == (1, 1)
    assert residuals[0, 0] == pytest.approx(residual, abs=1e-12), why


def test_residuals_turn_with_the_pose():
    """Beam 3 (270 degrees) of a robot facing +y points along +x, as beam 0 of a robot facing +x:
    the same reading gives the same residual, one row per pose and one column per beam."""
    frozen = _frozen()
    poses = np.array([[0.525, 1.0, 0.0], [0.525, 1.0, math.pi / 2]])
    residuals = frozen.beam_residuals(poses, np.array([0.9, 0.9]), np.array([0, 3]))
    assert residuals.shape == (2, 2)
    assert residuals[0, 0] == pytest.approx(0.1, abs=1e-12)
    assert residuals[1, 1] == pytest.approx(0.1, abs=1e-12)


def _room_grid(origin, rng, scans_per_pose=5):
    """A 3 x 3 m room with a box, mapped from noisy 64-beam scans (sigma 1 cm) at four poses."""
    arena = Arena(3.0, 3.0, boxes=[[1.8, 1.8, 2.3, 2.4]])
    sensor = lidar(num_beams=64)
    grid = OccupancyGrid(sensor, (80, 80), RES, LIDAR_LOG_ODDS, origin=origin)
    for pose in ([0.8, 0.8, 0.0], [2.2, 0.7, 1.5], [0.7, 2.2, -1.0], [1.4, 1.4, 2.5]):
        for _ in range(scans_per_pose):
            grid.update(np.array(pose), sensor.read(arena, np.array(pose), rng)[0])
    return arena, sensor, grid


@pytest.mark.parametrize("origin", [(-0.5, -0.5), (-0.525, -0.525)], ids=["border", "mid-cell"])
def test_surfaces_on_and_between_cell_borders_do_not_shift_the_best_pose(origin):
    """The room's walls fall on cell borders of a grid at (-0.5, -0.5) and on cell centres of one
    shifted half a cell. Mapped from noisy scans, the likelihood of a true scan peaks within 1 cm
    of the true pose either way: the field is centre to centre, so a surface on a border is not
    read a cell off (the 3b probes' one-sided bias). Searched on a 5 mm lattice of positions."""
    from rl_navigation.mapping.likelihood_field import FrozenGridMap

    arena, sensor, grid = _room_grid(origin, np.random.default_rng(0))
    frozen = FrozenGridMap.from_grid(grid, reach=REACH)
    truth = np.array([1.2, 1.0, 0.4])
    ranges = sensor.true_ranges(arena, truth[None])[0]
    beams = np.flatnonzero(ranges < sensor.max_range)
    offsets = np.linspace(-0.08, 0.08, 33)
    poses = np.array([[truth[0] + dx, truth[1] + dy, truth[2]] for dx in offsets for dy in offsets])
    log_likelihood = estimation.beam_log_likelihoods(
        frozen.beam_residuals(poses, ranges[beams], beams), frozen, 0.05, 0.1
    ).sum(axis=-1)
    best = poses[np.argmax(log_likelihood)]
    shift = np.hypot(*(best[:2] - truth[:2]))
    assert shift <= 0.01 + 1e-9, f"The best pose sits {shift:.3f} m from the truth."


# Free space -------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("point", "free", "passable", "why"),
    [
        ((1.0, 1.0), True, True, "observed free, 0.525 m from the wall"),
        (
            (1.375, 1.0),
            False,
            True,
            "0.15 m from the wall: within margin + res sqrt 2, not certain",
        ),
        ((1.8, 1.0), False, True, "unknown space: never drawn in, but a particle may pass"),
        ((1.51, 1.0), False, False, "inside an occupied cell"),
        ((-0.1, 1.0), False, False, "off the grid"),
        ((1.47, 0.01), False, True, "the grid's outer half-cell, 3 cm from the wall cell"),
    ],
)
def test_free_is_strict_and_passable_lenient(point, free, passable, why):
    """margin 0.1: free when the field minus res sqrt 2 exceeds it in an observed free cell;
    passable unless the field plus res sqrt 2 is within it, or the cell is occupied or off the
    grid."""
    frozen = _frozen()
    points = np.array([point])
    assert bool(frozen.free(points, 0.1)[0]) is free, f"free at {point}: {why}"
    assert bool(frozen.passable(points, 0.1)[0]) is passable, f"passable at {point}: {why}"


def _started_at(start, std=0.01):
    return MclLocalizer(
        _frozen(),
        WheelOdometry(noise_per_metre=0.0),
        np.array([*start, 0.0]),
        np.diag([std**2, std**2, 0.01**2]),
        rng=np.random.default_rng(0),
        settings=MclSettings(num_particles=200),
    )


def test_a_given_start_close_to_a_mapped_surface_draws_its_particles_where_passable():
    """A start 0.15 m from the wall (margin 0.1): not strictly free, since the grid cannot rule a
    collision out, but passable. The caller says the robot is there, so the start is drawn where
    the robot may be: before, every draw was refused and the filter could not start (judged seed
    366 of the 10 m 64-beam frozen-map row)."""
    mcl = _started_at((1.375, 1.0))
    particles = mcl.particles
    assert _frozen().passable(particles[:, :2], MclSettings().robot_radius).all()
    assert not _frozen().free(particles[:, :2], MclSettings().robot_radius).all(), (
        "the test needs a start the strict test refuses"
    )


def test_a_given_start_inside_a_mapped_wall_is_still_refused():
    """A start inside an occupied cell with a 1 cm spread: no draw is passable, so the filter
    refuses to start rather than put its particles in a wall."""
    with pytest.raises(ValueError, match="could not draw its particles"):
        _started_at((1.51, 1.0), std=0.001)


@pytest.mark.parametrize("margin", [0.05, 0.1, 0.15, 0.2])
def test_the_grids_outer_half_cell_reads_as_its_interior(margin):
    """Beside the wall, a point in the bottom row's outer half-cell (y = 0.01, where the bilinear
    stencil leaves the lattice) is as free and as passable as the same point inside the grid
    (y = 1.0): off the lattice is not far from every obstacle."""
    frozen = _frozen()
    edge, inner = np.array([[1.47, 0.01]]), np.array([[1.47, 1.0]])
    assert frozen.free(edge, margin)[0] == frozen.free(inner, margin)[0], f"free, margin {margin}"
    assert frozen.passable(edge, margin)[0] == frozen.passable(inner, margin)[0], (
        f"passable, margin {margin}"
    )


def test_a_mounts_offset_moves_the_end_point():
    """Mounts 0.1 m out from the centre: from (0.525, 1.0) facing +x, beam 0 starts at x = 0.625,
    so a reading of 0.9 m ends on the wall's centres (residual 0), not 0.1 m short."""
    from dataclasses import replace

    from rl_navigation.mapping.likelihood_field import FrozenGridMap

    sensor = replace(SENSOR, mount_radius=0.1)
    frozen = FrozenGridMap.from_grid(_grid(sensor), reach=REACH)
    residual = frozen.beam_residuals(np.array([[0.525, 1.0, 0.0]]), np.array([0.9]), np.array([0]))
    assert residual[0, 0] == pytest.approx(0.0, abs=1e-12)


def test_a_short_reach_clamps_residuals_but_not_free_space():
    """The reach clamps the residual (0.08 m here), but free and passable still see distances
    beyond it: with the field cut at the reach, nothing would ever be free for a robot of
    radius 0.1 m."""
    frozen = _frozen(reach=0.08)
    residual = frozen.beam_residuals(np.array([[0.525, 1.0, 0.0]]), np.array([0.8]), np.array([0]))
    assert residual[0, 0] == pytest.approx(0.08), "0.2 m from the wall reads the 0.08 m clamp."
    assert frozen.free(np.array([[1.0, 1.0]]), 0.1)[0], "0.525 m from the wall should be free."


def test_bounds_are_the_observed_cells_box():
    """Observed cells are columns 0 to 30 and every row: injection draws inside them, not in the
    unknown pad around the map."""
    np.testing.assert_allclose(_frozen().bounds, (0.0, 0.0, 1.55, 2.0), atol=1e-12)


def test_the_map_is_a_snapshot_of_the_grid():
    grid = _grid()
    frozen = _frozen(grid)
    before = frozen.beam_residuals(np.array([[0.525, 1.0, 0.0]]), np.array([0.9]), np.array([0]))
    grid.update(np.array([0.525, 1.0, 0.0]), np.array([0.9, 0.9, 0.9, 0.9]))
    after = frozen.beam_residuals(np.array([[0.525, 1.0, 0.0]]), np.array([0.9]), np.array([0]))
    np.testing.assert_array_equal(after, before, err_msg="Updating the grid changed the map.")


def test_the_field_reach_is_four_sigma():
    from rl_navigation.mapping.likelihood_field import REACH_SIGMAS, field_reach

    assert REACH_SIGMAS == 4.0
    assert field_reach(0.01, 0.15) == pytest.approx(4.0 * math.hypot(0.01, 0.15))


def test_the_sensor_limits_are_the_grids_sensors():
    frozen = _frozen()
    assert (frozen.min_range, frozen.max_range, frozen.noise_std, frozen.num_readings) == (
        SENSOR.min_range,
        SENSOR.max_range,
        SENSOR.noise_std,
        SENSOR.num_readings,
    )


@pytest.mark.parametrize(
    ("make", "match"),
    [
        (lambda: _frozen(_grid(hc_sr04())), "cones"),
        (lambda: _frozen(reach=0.0), "reach"),
        (
            lambda: _frozen(OccupancyGrid(SENSOR, (10, 10), RES, LIDAR_LOG_ODDS)),
            "observed",
        ),
    ],
    ids=["cones", "reach", "empty"],
)
def test_bad_maps_are_refused(make, match):
    with pytest.raises(ValueError, match=match):
        make()


def test_no_ray_is_cast(monkeypatch):
    """The likelihood field reads the end point alone: no cell walk, so no gap between a nudge past
    a border and TRAVERSE_TOLERANCE can arise."""
    frozen = _frozen()

    def refuse(*args, **kwargs):
        raise AssertionError("The likelihood field cast a ray.")

    monkeypatch.setattr(beams_module, "traverse_cells", refuse)
    monkeypatch.setattr(beams_module, "endpoint_visits", refuse)
    frozen.beam_residuals(np.array([[0.525, 1.0, 0.0]]), np.array([0.9]), np.array([0]))
    frozen.free(np.array([[1.0, 1.0]]), 0.1)
    frozen.passable(np.array([[1.0, 1.0]]), 0.1)


# The filter on a frozen map ---------------------------------------------------------------------


def test_mcl_tracks_a_still_robot_on_a_grid_built_from_scans():
    """The room mapped from noisy scans and frozen: MCL started 5 cm and 0.05 rad off a still
    robot settles within 2 cm of it."""
    from rl_navigation.mapping.likelihood_field import FrozenGridMap, field_reach

    rng = np.random.default_rng(1)
    arena, sensor, grid = _room_grid((-0.5, -0.5), rng)
    settings = MclSettings(num_particles=500, model_std=0.05)
    frozen = FrozenGridMap.from_grid(grid, reach=field_reach(sensor.noise_std, settings.model_std))
    truth = np.array([1.2, 1.0, 0.4])
    mcl = MclLocalizer(
        frozen,
        WheelOdometry(noise_per_metre=0.0),
        truth + [0.05, -0.03, 0.05],
        np.diag([0.05**2, 0.05**2, 0.05**2]),
        rng=rng,
        settings=settings,
    )
    for _ in range(15):
        mcl.predict([0.0, 0.0])
        mcl.update(sensor.read(arena, truth, rng)[0])
    error = np.hypot(*(mcl.pose[:2] - truth[:2]))
    assert error < 0.02, f"MCL on the frozen grid ended {error:.3f} m from a still robot."


def test_the_frozen_map_is_a_particle_map_to_mypy(tmp_path):
    """FrozenGridMap imports nothing from estimation and satisfies ParticleMap structurally; mypy
    checks that on a snippet, since it does not check tests/."""
    snippet = tmp_path / "conformance.py"
    snippet.write_text(
        "from rl_navigation.estimation import ParticleMap\n"
        "from rl_navigation.mapping.likelihood_field import FrozenGridMap\n\n\n"
        "def as_particle_map(frozen: FrozenGridMap) -> ParticleMap:\n"
        "    return frozen\n\n\n"
        "reveal_type(FrozenGridMap.from_grid)\n"
    )
    repo = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "-m", "mypy", "--config-file", str(repo / "pyproject.toml"), str(snippet)],
        cwd=repo,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert "likelihood_field.FrozenGridMap" in result.stdout, (
        f"mypy did not resolve FrozenGridMap (a missing module is silent here):\n{result.stdout}"
    )
    assert result.returncode == 0, f"FrozenGridMap is not a ParticleMap:\n{result.stdout}"
