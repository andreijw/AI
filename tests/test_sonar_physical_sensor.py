"""rl_navigation.sim.sensors: the opt-in physical echo model of a RangeSensor (hc_sr04_physical)."""

import dataclasses
import math
from statistics import NormalDist
from typing import cast

import numpy as np
import pytest

from rl_navigation.estimation.maps import SensorMap
from rl_navigation.sim import World
from rl_navigation.sim.echoes import ping
from rl_navigation.sim.geometry import Arena
from rl_navigation.sim.layouts import LayoutParams, generate_layout
from rl_navigation.sim.sensors import RangeSensor, hc_sr04, hc_sr04_physical, lidar
from rl_navigation.sim.ultrasound import HC_SR04_MODEL
from tests.navigation_cases import free_poses

EMPTY = Arena(width=5.0, height=5.0)
# The middle sonar sits 0.1 m ahead of the centre: from (3.9, 2.5) facing +x it is 1 m from x = 5.
FACING_WALL = (3.9, 2.5)


def _layout_arena() -> Arena:
    return generate_layout(np.random.default_rng(4), LayoutParams()).arena


class FixedDraws:
    """Stands in for a generator: the same standard normals and uniforms on every call."""

    def __init__(self, normal: float, uniform: float) -> None:
        self.normal, self.uniform = normal, uniform

    def standard_normal(self, size: int) -> np.ndarray:
        return np.full(size, self.normal)

    def random(self, size: int) -> np.ndarray:
        return np.full(size, self.uniform)


def _fixed(normal: float, uniform: float) -> np.random.Generator:
    return cast(np.random.Generator, FixedDraws(normal, uniform))


def quiet(model_jitter_db: float = 0.0, noise_std: float = 0.0) -> RangeSensor:
    """hc_sr04_physical() with the given amplitude jitter and timing noise."""
    sensor = hc_sr04_physical()
    assert sensor.echo_model is not None
    model = dataclasses.replace(sensor.echo_model, amplitude_jitter_db=model_jitter_db)
    return dataclasses.replace(sensor, echo_model=model, noise_std=noise_std)


def cone_reference(
    sensor: RangeSensor, arena: Arena, pose: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Today's cone reading, written out: one normal then one uniform per reading."""
    true = sensor.true_ranges(arena, pose)[0]
    noise = rng.standard_normal(len(true))
    lost = rng.random(len(true)) < sensor.dropout_prob
    readings = np.clip(true + sensor.noise_std * noise, sensor.min_range, sensor.max_range)
    return np.where(lost, sensor.max_range, readings)


def ping_reference(
    sensor: RangeSensor, arena: Arena, pose: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """The physical reading, written out against ping: the normal is the timing noise, the
    uniform's inverse normal CDF times the model's jitter is the amplitude jitter."""
    model = sensor.echo_model
    assert model is not None
    poses = pose.reshape(1, 3)
    origins = sensor.mount_origins(poses)[0]
    axes = poses[0, 2] + sensor.mount_angles
    normals = rng.standard_normal(sensor.num_readings)
    uniforms = rng.random(sensor.num_readings)
    readings = [
        ping(
            arena,
            origins[k],
            float(axes[k]),
            model,
            jitter_db=model.amplitude_jitter_db * NormalDist().inv_cdf(float(uniforms[k])),
            timing_noise_m=sensor.noise_std * float(normals[k]),
        )[0]
        for k in range(sensor.num_readings)
    ]
    return np.clip(readings, sensor.min_range, sensor.max_range)


# --- every existing path, bit for bit ---------------------------------------------------------


def test_a_range_sensor_has_no_echo_model_by_default():
    assert RangeSensor(mount_angles=[0.0]).echo_model is None
    assert hc_sr04().echo_model is None, "hc_sr04() must keep the cone model."
    assert lidar().echo_model is None, "lidar() must keep the cone model."


@pytest.mark.parametrize("make", [hc_sr04, lidar], ids=["hc_sr04", "lidar"])
def test_the_cone_sensors_read_and_draw_exactly_as_before(make):
    sensor, arena = make(), _layout_arena()
    for seed, pose in enumerate(free_poses(arena, 6, seed=2)):
        rng, reference_rng = np.random.default_rng(seed), np.random.default_rng(seed)
        readings, _ = sensor.read(arena, pose, rng)
        expected = cone_reference(sensor, arena, pose, reference_rng)
        np.testing.assert_array_equal(
            readings, expected, err_msg="The cone sensor's readings changed for a fixed seed."
        )
        assert rng.bit_generator.state == reference_rng.bit_generator.state, (
            "The cone sensor should draw one normal and one uniform per reading, as before."
        )


# --- the physical mode -------------------------------------------------------------------------


def test_hc_sr04_physical_has_hc_sr04s_mounts_limits_and_noise():
    physical, cone = hc_sr04_physical(), hc_sr04()
    np.testing.assert_array_equal(physical.mount_angles, cone.mount_angles)
    np.testing.assert_array_equal(physical.ray_offsets, cone.ray_offsets)
    assert (physical.min_range, physical.max_range) == (cone.min_range, cone.max_range)
    assert (physical.noise_std, physical.mount_radius) == (0.01, cone.mount_radius)
    assert physical.echo_model is HC_SR04_MODEL, "The preset should use the HC-SR04 echo model."


def test_the_physical_sensor_advances_the_generator_as_the_cone_does():
    arena = _layout_arena()
    for seed, pose in enumerate(free_poses(arena, 6, seed=3)):
        cone_rng, physical_rng = np.random.default_rng(seed), np.random.default_rng(seed)
        hc_sr04().read(arena, pose, cone_rng)
        hc_sr04_physical().read(arena, pose, physical_rng)
        assert physical_rng.bit_generator.state == cone_rng.bit_generator.state, (
            "With an echo model, read must draw the same two numbers per reading as the cone."
        )


def test_the_physical_sensor_returns_the_cone_true_ranges():
    arena = _layout_arena()
    pose = free_poses(arena, 1, seed=5)[0]
    _, true = hc_sr04_physical().read(arena, pose, np.random.default_rng(0))
    np.testing.assert_array_equal(
        true,
        hc_sr04().true_ranges(arena, pose)[0],
        err_msg="true_ranges stays the cone, the estimators' measurement model.",
    )


@pytest.mark.parametrize("noise_std, jitter_db", [(0.01, 1.0), (0.05, 6.0)])
def test_physical_readings_equal_ping_reading_by_reading(noise_std, jitter_db):
    sensor, arena = quiet(jitter_db, noise_std), _layout_arena()
    for seed, pose in enumerate(free_poses(arena, 8, seed=6)):
        readings, _ = sensor.read(arena, pose, np.random.default_rng(seed))
        expected = ping_reference(sensor, arena, pose, np.random.default_rng(seed))
        np.testing.assert_allclose(
            readings,
            expected,
            rtol=1e-12,
            atol=0.0,
            err_msg="Each reading should be ping's, with the uniform as the jitter and the "
            "normal as the timing noise.",
        )


def test_facing_a_wall_squarely_at_one_metre_the_middle_sonar_reads_one_metre():
    # The +-60 degree sonars read the arena's corners at 2.636 m; the +-30 degree ones see the
    # wall at 30 degrees, past the ~29 degree detection angle at 1 m, and hear nothing.
    readings, _ = quiet().read(EMPTY, np.array([*FACING_WALL, 0.0]), np.random.default_rng(0))
    assert readings[2] == pytest.approx(1.0, abs=1e-9)
    np.testing.assert_allclose(readings, [2.636, 4.0, 1.0, 4.0, 2.636], atol=5e-4)


def test_each_sonar_pings_along_its_own_mount_angle():
    # Turned 30 degrees clockwise, the +30 degree sonar (index 3) faces the wall at x = 5 squarely
    # from (4.0, 2.5): 1 m. The -30 degree one points 60 degrees off the wall and hears nothing.
    # A mount direction taken with the wrong sign swaps the two (the square-wall test is symmetric).
    pose = np.array([*FACING_WALL, math.radians(-30.0)])
    readings, _ = quiet().read(EMPTY, pose, np.random.default_rng(0))
    assert readings[3] == pytest.approx(1.0, abs=1e-9), "The +30 degree sonar faces the wall."
    assert readings[1] > 1.5, "The -30 degree sonar faces away from that wall."


def test_a_wall_at_30_degrees_incidence_reads_max_range():
    pose = np.array([*FACING_WALL, math.radians(30.0)])
    readings, true = quiet().read(EMPTY, pose, np.random.default_rng(0))
    assert true[2] < 1.1, "The cone sees the wall about 1.1 m away."
    assert readings[2] == 4.0, "Past the detection angle the wall is silent: max_range."


def test_dropout_prob_has_no_effect_in_physical_mode():
    arena, sensor = _layout_arena(), hc_sr04_physical()
    for seed, pose in enumerate(free_poses(arena, 5, seed=7)):
        kept, _ = sensor.read(arena, pose, np.random.default_rng(seed), dropout_prob=0.0)
        dropped, _ = sensor.read(arena, pose, np.random.default_rng(seed), dropout_prob=1.0)
        np.testing.assert_array_equal(kept, dropped, err_msg="dropout_prob must be ignored.")
    lost_everywhere = dataclasses.replace(sensor, dropout_prob=1.0)
    readings, _ = lost_everywhere.read(EMPTY, np.array([*FACING_WALL, 0.0]), _fixed(0.0, 0.5))
    assert readings[2] == pytest.approx(1.0, abs=1e-9), "The sensor's dropout_prob is ignored too."


@pytest.mark.parametrize("uniform", [0.0, 1e-9])
def test_a_low_uniform_is_a_weak_echo_that_can_be_lost(uniform):
    # A wall 3 m ahead is heard with no jitter; with 10 dB of jitter a uniform near 0 (about -6
    # standard deviations) takes 60 dB off the echo. A uniform of exactly 0 must not raise.
    pose = np.array([1.9, 2.5, 0.0])
    heard, _ = quiet(10.0).read(EMPTY, pose, _fixed(0.0, 0.5))
    lost, _ = quiet(10.0).read(EMPTY, pose, _fixed(0.0, uniform))
    assert heard[2] == pytest.approx(3.0, abs=0.01), "A median uniform means no jitter."
    assert lost[2] == 4.0, "A strongly negative jitter should lose the echo (max_range)."


def test_a_high_uniform_is_a_strong_echo():
    # An on-axis wall 4.4 m away is past the ~4.34 m a ping detects without jitter; a uniform of
    # 0.999 (+3.1 standard deviations, +9.3 dB at 3 dB) brings its echo in. max_range is raised
    # to 6 m so the reading is not clipped.
    sensor = dataclasses.replace(quiet(3.0), max_range=6.0)
    pose = np.array([0.5, 2.5, 0.0])  # middle mount at x = 0.6, 4.4 m from x = 5
    weak, _ = sensor.read(EMPTY, pose, _fixed(0.0, 0.5))
    strong, _ = sensor.read(EMPTY, pose, _fixed(0.0, 0.999))
    assert weak[2] == 6.0, "An on-axis wall past the detection range is lost without jitter."
    assert 4.4 <= strong[2] < 4.45, "A positive jitter should bring the far wall's echo in."


def test_noise_std_adds_to_the_physical_range():
    pose = np.array([*FACING_WALL, 0.0])
    readings, _ = quiet(noise_std=0.05).read(EMPTY, pose, _fixed(1.0, 0.5))
    assert readings[2] == pytest.approx(1.05, abs=1e-9), "noise_std * z is added to the range."
    argument, _ = quiet().read(EMPTY, pose, _fixed(-1.0, 0.5), noise_std=0.03)
    assert argument[2] == pytest.approx(0.97, abs=1e-9), "read's noise_std argument is used."


def test_physical_readings_are_clipped_to_the_minimum_range():
    pose = np.array([4.89, 2.5, 0.0])  # middle mount 0.01 m from the wall, under 0.02 m
    readings, _ = quiet().read(EMPTY, pose, _fixed(0.0, 0.5))
    assert readings[2] == 0.02


def test_world_and_sensor_map_run_with_the_physical_sensor():
    arena = _layout_arena()
    start = free_poses(arena, 1, seed=8, margin=0.3)[0]
    sensor = hc_sr04_physical()
    world = World(arena, sensor, start, goal=start[:2])
    rng = np.random.default_rng(9)
    for _ in range(5):
        world.step(0.2, 0.5, rng)
        readings, true = world.read_sensors(rng)
        assert readings.shape == (5,) and true.shape == (5,)
        assert np.all((readings >= sensor.min_range) & (readings <= sensor.max_range))
        np.testing.assert_array_equal(
            SensorMap(arena, sensor).expected_ranges(world.pose)[0],
            true,
            err_msg="SensorMap keeps the cone model under the physical sensor.",
        )
