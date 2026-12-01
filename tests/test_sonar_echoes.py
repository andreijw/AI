"""rl_navigation.sim.echoes: specular echoes in an arena and the reading of one ping."""

import dataclasses
import math

import numpy as np
import pytest

from rl_navigation.sim.echoes import EchoKind, echoes, ping
from rl_navigation.sim.geometry import Arena
from rl_navigation.sim.ultrasound import HC_SR04_MODEL
from tests.navigation_cases import free_poses

MODEL = HC_SR04_MODEL


def half_wave() -> float:
    """One carrier cycle of range: lambda / 2, since the echo is a round trip."""
    return MODEL.wavelength_m / 2.0


def on_axis_snr(r: float) -> float:
    """A plane's echo over the threshold, on axis at r: the threshold is the same echo at
    ``detection_range_m`` (R0), so the ratio is (R0 / r) 10^(alpha 2 (R0 - r) / 20)."""
    r0, alpha = MODEL.detection_range_m, MODEL.absorption_db_per_m
    return r0 / r * 10 ** (alpha * 2.0 * (r0 - r) / 20.0)


def test_a_wall_faced_squarely_reads_its_distance():
    # A plane 1 m away on axis is 22.3 dB over the threshold (13.1 dB of spreading, 9.2 of
    # absorption): it crosses on the first cycle, which the reading does not count.
    reading, kind = ping(Arena(5.0, 5.0), np.array([1.0, 2.5]), math.pi, MODEL)
    assert reading == pytest.approx(1.0, abs=1e-12)
    assert kind is EchoKind.PLANE


def test_a_planes_echo_falls_as_one_over_twice_the_range_and_with_absorption_both_ways():
    found = echoes(Arena(5.0, 5.0), np.array([1.0, 2.5]), math.pi, MODEL)
    wall = np.isclose(found.ranges, 1.0) & (found.kinds == EchoKind.PLANE)
    assert wall.sum() == 1, "The wall at x = 0 should give one plane echo 1 m away."
    assert found.snr[wall][0] == pytest.approx(on_axis_snr(1.0), rel=1e-9)
    assert found.off_axis[wall][0] == pytest.approx(0.0, abs=1e-12)


def test_an_oblique_wall_reads_its_perpendicular_distance_not_the_axis_distance():
    # Axis 20 degrees off the wall's normal: the echo comes back along the normal, 1 m, not along the
    # axis (1 / cos 20 = 1.064 m). 20 degrees off axis is D^2 = J1(2)^2 = 0.333 (-9.6 dB), still
    # 12.7 dB over the threshold: the first cycle.
    origin = np.array([1.0, 2.5])
    for beta in (math.radians(20.0), -math.radians(20.0)):
        reading, kind = ping(Arena(5.0, 5.0), origin, math.pi + beta, MODEL)
        assert reading == pytest.approx(1.0, abs=1e-12), "An oblique wall reads its normal."
        assert kind is EchoKind.PLANE


def test_a_wall_past_the_specular_angle_is_silent():
    # 45 degrees off the normal is past the piston's first null (40.9 degrees); the two-way side lobe
    # is about -29 dB, below the 22 dB margin at 1 m. The far walls and corners are past range.
    reading, kind = ping(Arena(20.0, 20.0), np.array([1.0, 10.0]), 0.75 * math.pi, MODEL)
    assert reading == math.inf and kind is None


def test_a_corner_answers_when_both_its_walls_are_silent():
    # Facing the corner (0, 0) from (1, 1): both walls are 45 degrees off axis and silent, and the
    # corner, a retro-reflector on axis sqrt(2) m away, 18.2 dB over the threshold, answers.
    reading, kind = ping(Arena(3.0, 3.0), np.array([1.0, 1.0]), 1.25 * math.pi, MODEL)
    assert reading == pytest.approx(math.sqrt(2.0), abs=1e-12)
    assert kind is EchoKind.CORNER


def test_a_cylinder_reads_its_near_surface_one_cycle_late():
    # Centre 2 m away, radius 0.3 m: the near point is 1.7 m away. A plane there would be 15.85 dB
    # over the threshold; the convex surface spreads the echo by sqrt(R / (R + r)) = sqrt(0.3 / 2.0)
    # (-8.2 dB), leaving 7.6 dB, which crosses after -tau ln(1 - 1/2.40) = 42.9 us = 1.71 cycles:
    # the second cycle, so the reading is one half-wavelength long.
    arena = Arena(10.0, 10.0, circle_centers=[[5.0, 5.0]], circle_radii=[0.3])
    origin = np.array([3.0, 5.0])
    found = echoes(arena, origin, 0.0, MODEL)
    cylinder = found.kinds == EchoKind.CYLINDER
    assert found.ranges[cylinder] == pytest.approx([1.7], abs=1e-12)
    assert found.snr[cylinder][0] == pytest.approx(
        on_axis_snr(1.7) * math.sqrt(0.3 / 2.0), rel=1e-9
    )
    reading, kind = ping(arena, origin, 0.0, MODEL)
    assert reading == pytest.approx(1.7 + half_wave(), abs=1e-12)
    assert kind is EchoKind.CYLINDER


def test_an_occluded_surface_is_never_heard():
    # A box face 1 m ahead hides the wall at x = 10, 9 m along the same line.
    arena = Arena(10.0, 10.0, boxes=[[2.0, 4.5, 2.5, 5.5]])
    found = echoes(arena, np.array([1.0, 5.0]), 0.0, MODEL)
    assert not np.isclose(found.ranges, 9.0).any(), "The wall behind the box should be hidden."
    assert not np.isclose(found.ranges, 1.5).any(), "The box's far face should be hidden."
    reading, kind = ping(arena, np.array([1.0, 5.0]), 0.0, MODEL)
    assert reading == pytest.approx(1.0, abs=1e-12) and kind is EchoKind.PLANE


def test_a_convex_corner_is_a_weak_echo():
    # From (3, 3) facing the box corner (4, 4): neither face has a perpendicular foot, so only the
    # corner's diffraction, edge_strength / r^2 = 0.05 / 2, about 23 dB under a plane at sqrt(2) m,
    # which leaves it under the threshold. With edge_strength 1 m it is heard. The two side corners,
    # (5, 4) and (4, 5), are grazed by their rays and visible too, sqrt(5) m away; the far one is not.
    arena = Arena(10.0, 10.0, boxes=[[4.0, 4.0, 5.0, 5.0]])
    origin, axis = np.array([3.0, 3.0]), 0.25 * math.pi
    found = echoes(arena, origin, axis, MODEL)
    edges = found.kinds == EchoKind.EDGE
    r = math.sqrt(2.0)
    np.testing.assert_allclose(np.sort(found.ranges[edges]), [r, math.sqrt(5.0), math.sqrt(5.0)])
    near = edges & np.isclose(found.ranges, r)
    assert found.snr[near][0] == pytest.approx(on_axis_snr(r) * MODEL.edge_strength_m * 2.0 / r)
    assert ping(arena, origin, axis, MODEL) == (math.inf, None)
    loud = dataclasses.replace(MODEL, edge_strength_m=1.0)
    reading, kind = ping(arena, origin, axis, loud)
    assert reading == pytest.approx(r, abs=1e-12) and kind is EchoKind.EDGE


def test_nothing_behind_the_transducer_is_heard():
    found = echoes(Arena(5.0, 5.0), np.array([1.0, 2.5]), 0.0, MODEL)
    assert np.all(found.off_axis < math.pi / 2.0)
    assert not np.isclose(found.ranges, 1.0).any(), "The wall 1 m behind should not echo."


def test_a_planes_echo_weakens_with_range():
    distances = np.linspace(0.2, 4.4, 15)
    snr = []
    for d in distances:
        found = echoes(Arena(10.0, 10.0), np.array([d, 5.0]), math.pi, MODEL)
        wall = np.isclose(found.ranges, d) & (found.kinds == EchoKind.PLANE)
        snr.append(found.snr[wall][0])
    assert np.all(np.diff(snr) < 0.0), "A farther wall should echo more weakly."


def test_the_range_bias_is_a_whole_number_of_half_wavelengths():
    rng = np.random.default_rng(7)
    detected = 0
    for d, beta in zip(rng.uniform(0.1, 4.4, 200), rng.uniform(-0.5, 0.5, 200), strict=True):
        reading, _ = ping(Arena(10.0, 10.0), np.array([d, 5.0]), math.pi + beta, MODEL)
        if math.isinf(reading):
            continue
        detected += 1
        cycles = (reading - d) / half_wave()
        assert cycles == pytest.approx(round(cycles), abs=1e-9) and 0 <= round(cycles) <= 7, (
            f"A wall {d:.3f} m away read {reading:.4f} m: the bias should be whole half-waves."
        )
    assert detected > 50, "Most of these pings should be heard."


def test_amplitude_jitter_can_silence_an_echo_and_timing_noise_adds_to_the_range():
    arena, origin = Arena(5.0, 5.0), np.array([1.0, 2.5])
    assert ping(arena, origin, math.pi, MODEL, jitter_db=-30.0) == (math.inf, None)
    reading, _ = ping(arena, origin, math.pi, MODEL, timing_noise_m=0.003)
    assert reading == pytest.approx(1.003, abs=1e-12)


def test_mirroring_the_arena_mirrors_the_readings():
    width = 6.0
    arena = Arena(
        width, 4.0, circle_centers=[[1.5, 3.0]], circle_radii=[0.4], boxes=[[3.5, 0.8, 4.6, 1.7]]
    )
    mirrored = Arena(
        width,
        4.0,
        circle_centers=[[width - 1.5, 3.0]],
        circle_radii=[0.4],
        boxes=[[width - 4.6, 0.8, width - 3.5, 1.7]],
    )
    poses = free_poses(arena, 40, seed=5)
    assert len(poses) >= 20
    for x, y, theta in poses:
        reading, kind = ping(arena, np.array([x, y]), theta, MODEL)
        mirror_reading, mirror_kind = ping(
            mirrored, np.array([width - x, y]), math.pi - theta, MODEL
        )
        assert kind is mirror_kind
        if math.isfinite(reading):
            assert mirror_reading == pytest.approx(reading, rel=1e-9)
        else:
            assert math.isinf(mirror_reading)


def test_echoes_returns_parallel_arrays():
    arena = Arena(5.0, 5.0, circle_centers=[[3.0, 3.0]], circle_radii=[0.3], boxes=[[1, 1, 2, 2]])
    found = echoes(arena, np.array([0.5, 4.0]), -0.6, MODEL)
    n = len(found.ranges)
    assert n > 0
    assert found.snr.shape == found.kinds.shape == found.off_axis.shape == (n,)
    assert np.all(found.ranges > 0.0) and np.all(found.snr >= 0.0)


def test_a_transducer_facing_away_from_everything_hears_nothing():
    # Outside the arena's west wall, pointing west: every surface is behind it.
    found = echoes(Arena(5.0, 5.0), np.array([-1.0, 2.5]), math.pi, MODEL)
    assert len(found.ranges) == len(found.snr) == len(found.kinds) == 0
    assert ping(Arena(5.0, 5.0), np.array([-1.0, 2.5]), math.pi, MODEL) == (math.inf, None)


def test_the_burst_loses_an_on_axis_plane_short_of_r0():
    # R0 = 4.5 m is where the echo reaches the threshold at steady state, but the 8-cycle envelope
    # reaches only 0.919 of it (0.73 dB): the plane is lost where 20 log10(R0 / r) plus the two-way
    # absorption 2 alpha (R0 - r) falls under 0.73 dB, at about 4.34 m.
    arena = Arena(30.0, 30.0)
    near, _ = ping(arena, np.array([4.33, 15.0]), math.pi, MODEL)
    assert near == pytest.approx(4.33 + 7 * half_wave(), abs=1e-9), (
        "A plane just inside the burst's limit should cross on the last cycle."
    )
    assert ping(arena, np.array([4.35, 15.0]), math.pi, MODEL) == (math.inf, None)
