"""What an estimator needs of a map: the ranges a sensor would read from given poses (the EKF's
:class:`RangeMap`), or where particles may be and how a scan weighs them (MCL's
:class:`ParticleMap`)."""

import dataclasses
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray

from rl_navigation.sim.geometry import Arena, FloatArray, clearance
from rl_navigation.sim.sensors import RangeLimits, RangeSensor
from rl_navigation.sim.sensors import usable_readings as sim_usable_readings


class RangeMap(Protocol):
    """A known map seen through a range sensor.

    The EKF depends on this and nothing else of the map, so a known ``Arena`` (here) and any other
    map with a ray caster plug in the same way. The particle filter asks for a
    :class:`ParticleMap` instead, which casts no ray.
    """

    @property
    def min_range(self) -> float:
        """Nearest distance the sensor reports, in metres."""
        ...

    @property
    def max_range(self) -> float:
        """Farthest distance the sensor reports, in metres; a lost reading reads this."""
        ...

    @property
    def noise_std(self) -> float:
        """Standard deviation of a reading's Gaussian noise, in metres."""
        ...

    def expected_ranges(self, poses: ArrayLike) -> FloatArray:
        """Noiseless, unclipped ranges from ``(P, 3)`` poses ``(x, y, theta)``: ``(P, N)``,
        ``inf`` where a beam meets nothing."""
        ...

    def free(self, points: ArrayLike, margin: float) -> NDArray[np.bool_]:
        """``(P,)``: whether each of the ``(P, 2)`` points is more than ``margin`` metres from
        every obstacle and wall (a robot of that radius could stand there). Points inside an
        obstacle or beyond the walls are never free. The EKF asks it with margin 0 to tell an
        estimate no robot could have."""
        ...


class ParticleSpace(Protocol):
    """Where a particle filter's particles may be: drawn (``free``) and moved (``passable``).

    ``free`` is strict and ``passable`` may be lenient: a map that knows its obstacles only
    roughly (a grid) blocks a move only where a collision is certain, so that particles follow a
    robot passing close to a surface, but draws a global start or an injected particle only where a
    robot certainly fits. A start around a given pose is drawn where passable: the caller vouches
    for it. On the true arena the two are the same.
    """

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """``(x_min, y_min, x_max, y_max)`` in metres: every free point lies inside."""
        ...

    def free(self, points: ArrayLike, margin: float) -> NDArray[np.bool_]:
        """``(P,)``: :meth:`RangeMap.free`. The filter draws its global start and injected
        particles only where this holds."""
        ...

    def passable(self, points: ArrayLike, margin: float) -> NDArray[np.bool_]:
        """``(P,)``: whether a robot of radius ``margin`` may move to each of the ``(P, 2)``
        points. Never stricter than :meth:`free`; the filter's motion, the jitter after
        resampling and a start around a given pose ask this, and a particle whose move it refuses
        stays where it was."""
        ...


class NoisyRangeLimits(RangeLimits, Protocol):
    """A sensor's limits and its Gaussian noise: what a beam likelihood needs of a map."""

    @property
    def noise_std(self) -> float:
        """Standard deviation of a reading's Gaussian noise, in metres."""
        ...


class BeamMeasurement(NoisyRangeLimits, Protocol):
    """A scan as a particle filter reads it: per-beam residuals of each pose.

    How a residual is made is the map's: the reading minus the expected range of a ray cast
    (:class:`SensorMap`), or the distance of the beam's end point from the nearest mapped surface (a
    likelihood field). The filter turns residuals into likelihoods with its own noise model.
    """

    @property
    def num_readings(self) -> int:
        """Number of readings in a scan, one per beam."""
        ...

    def beam_residuals(self, poses: ArrayLike, readings: ArrayLike, beams: ArrayLike) -> FloatArray:
        """``(P, M)`` residuals in metres of the ``(M,)`` usable ``readings`` of beams ``beams``
        (indices into the scan) from each of the ``(P, 3)`` poses: 0 where the map explains a
        reading exactly, all finite."""
        ...


class ParticleMap(ParticleSpace, BeamMeasurement, Protocol):
    """What :class:`~rl_navigation.estimation.MclLocalizer` needs of a map: where particles may
    be, and how a scan weighs them. It casts no ray itself, so a map without a ray caster (a
    grid's likelihood field) plugs in as :class:`SensorMap` does."""


def capped_residuals(readings: ArrayLike, expected: ArrayLike, max_range: float) -> FloatArray:
    """``z - min(z_hat, max_range)``: the residuals of readings against ray-cast ranges, a beam
    that meets nothing (``inf``) or meets a surface beyond the sensor's reach counting as
    ``max_range``.

    Args:
        readings: ``(M,)`` usable readings.
        expected: ``(P, M)`` expected ranges, unclipped.
        max_range: The sensor's farthest range in metres.

    Returns:
        ``(P, M)`` residuals in metres.
    """
    capped = np.minimum(np.asarray(expected, dtype=np.float64), max_range)
    residuals: FloatArray = np.asarray(readings, dtype=np.float64) - capped
    return residuals


def usable_readings(readings: FloatArray, range_map: RangeLimits) -> NDArray[np.bool_]:
    """``(N,)``: the readings that carry a range, ``min_range < z < max_range``.

    The simulator's rule, :func:`rl_navigation.sim.sensors.usable_readings`, which the mapper
    shares: a dropout, a driver's NaN and "nothing within range" all read as unusable, as does a
    reading clipped at ``min_range``.
    """
    return sim_usable_readings(readings, range_map)


@dataclass(frozen=True, eq=False)
class SensorMap:
    """A :class:`ParticleMap` for a known :class:`Arena` and a :class:`RangeSensor`: the expected
    ranges are the simulator's own ray casts (mounts, cones, walls, circles and boxes).

    Args:
        arena: The known map.
        sensor: The sensor's geometry and noise; its ``noise_std`` is the filter's range noise.
    """

    arena: Arena
    sensor: RangeSensor

    @property
    def min_range(self) -> float:
        return self.sensor.min_range

    @property
    def max_range(self) -> float:
        return self.sensor.max_range

    @property
    def noise_std(self) -> float:
        return self.sensor.noise_std

    @property
    def num_readings(self) -> int:
        return self.sensor.num_readings

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        return 0.0, 0.0, float(self.arena.width), float(self.arena.height)

    def expected_ranges(self, poses: ArrayLike) -> FloatArray:
        return self.sensor.true_ranges(self.arena, poses)

    def free(self, points: ArrayLike, margin: float) -> NDArray[np.bool_]:
        free: NDArray[np.bool_] = clearance(self.arena, points) > margin
        return free

    def passable(self, points: ArrayLike, margin: float) -> NDArray[np.bool_]:
        """:meth:`free`: the true arena's obstacles are exact."""
        return self.free(points, margin)

    def expected_beam_ranges(self, poses: ArrayLike, beams: ArrayLike) -> FloatArray:
        """Casts only the chosen mounts, so a few beams cost a few beams' casts."""
        mounts = self.sensor.mount_angles[np.asarray(beams, dtype=np.intp)]
        return dataclasses.replace(self.sensor, mount_angles=mounts).true_ranges(self.arena, poses)

    def beam_residuals(self, poses: ArrayLike, readings: ArrayLike, beams: ArrayLike) -> FloatArray:
        """:func:`capped_residuals` of :meth:`expected_beam_ranges`."""
        return capped_residuals(readings, self.expected_beam_ranges(poses, beams), self.max_range)
