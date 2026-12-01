"""Specular echoes of a pulse-echo range sensor in an :class:`~rl_navigation.sim.geometry.Arena`.

A smooth surface returns sound to the sensor only from its specular points, where its normal points
back at the sensor (Kuc and Siegel 1987, IEEE PAMI 9(6); Leonard and Durrant-Whyte 1992, *Directed
Sonar Sensing for Mobile Robot Navigation*, ch. 2). So a wall seen at an angle echoes from the foot
of the perpendicular, at the perpendicular distance, if that direction is inside the beam, and is
silent otherwise. This module finds those points for one sensor that sends and receives at the same
place (monostatic):

- **planes**: the foot of the perpendicular on each segment (the arena's walls, box edges and free
  walls), echo ``D^2 / (2 r)``, the image source twice as far;
- **cylinders**: the near point on the line to each circle's centre, echo ``D^2 / (2 r)`` times
  ``sqrt(R / (R + r))``, the convex mirror's extra spreading in its curved plane (geometric
  acoustics);
- **concave corners**: the arena's four corners, retro-reflecting dihedrals, echo
  ``corner_gain D^2 / (2 r)``; corners where obstacles meet each other or a wall are not modelled;
- **convex edges**: box corners, a weak diffracted echo ``D^2 edge_strength / r^2``.

``D`` is the piston directivity at the echo's angle off the axis, ``r`` the range, and every echo
also loses ``2 r`` times the absorption. A point is kept only when the straight path to it is clear
(:func:`~rl_navigation.sim.geometry.cast_rays` reaches it) and it is in front of the transducer. The
2D arena stands for walls and obstacles taller than the beam; the floor's echo is not modelled.
"""

import math
from enum import IntEnum
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

from rl_navigation.sim.geometry import Arena, FloatArray, cast_rays
from rl_navigation.sim.kinematics import wrap_angle
from rl_navigation.sim.ultrasound import TransducerModel, detection, piston_directivity

# A candidate is visible when the ray toward it travels at least its range less this share of it, so
# a ray that meets the surface exactly at the candidate is not counted as blocked by rounding.
VISIBILITY_TOLERANCE = 1e-9


class EchoKind(IntEnum):
    """What returned an echo."""

    PLANE = 0
    CYLINDER = 1
    CORNER = 2
    EDGE = 3


class Echo(NamedTuple):
    """Candidate echoes, as parallel ``(K,)`` arrays.

    Attributes:
        ranges: Distance from the transducer to each reflecting point, in metres.
        snr: Steady-state amplitude over the detection threshold (linear; 1 is just at it).
        kinds: :class:`EchoKind` values.
        off_axis: Angle between the transducer's axis and the direction to the point, radians.
    """

    ranges: FloatArray
    snr: FloatArray
    kinds: NDArray[np.int64]
    off_axis: FloatArray


def _candidates(arena: Arena, origin: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Every reflecting point before visibility: ``(points (K, 2), kinds (K,), radii (K,))``,
    the radii being each cylinder's radius and 0 elsewhere."""
    a = arena.segments[:, 0]
    edge = arena.segments[:, 1] - a
    length2 = np.einsum("ij,ij->i", edge, edge)
    u = np.einsum("ij,ij->i", origin - a, edge) / np.maximum(length2, 1e-300)
    on_segment = (u >= 0.0) & (u <= 1.0) & (length2 > 0.0)
    feet = a[on_segment] + u[on_segment, None] * edge[on_segment]

    to_centre = arena.circle_centers - origin
    distance = np.linalg.norm(to_centre, axis=1)
    outside = distance > arena.circle_radii
    unit = to_centre[outside] / distance[outside, None]
    near = arena.circle_centers[outside] - unit * arena.circle_radii[outside, None]

    w, h = arena.width, arena.height
    corners = np.array([[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]])
    x0, y0, x1, y1 = arena.boxes.T
    box_corners = np.concatenate(
        [np.stack(pair, axis=-1) for pair in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
    ).reshape(-1, 2)

    groups = [
        (feet, EchoKind.PLANE, np.zeros(len(feet))),
        (near, EchoKind.CYLINDER, arena.circle_radii[outside]),
        (corners, EchoKind.CORNER, np.zeros(4)),
        (box_corners, EchoKind.EDGE, np.zeros(len(box_corners))),
    ]
    points = np.concatenate([group[0] for group in groups])
    kinds = np.concatenate([np.full(len(group[0]), int(group[1])) for group in groups])
    radii = np.concatenate([group[2] for group in groups])
    return points, kinds, radii


def echoes(arena: Arena, origin: ArrayLike, axis: float, model: TransducerModel) -> Echo:
    """The visible specular echoes of one transducer at ``origin`` pointing along ``axis``.

    Args:
        arena: The arena.
        origin: ``(2,)`` the transducer's position.
        axis: The direction it points, in radians.
        model: The transducer, its threshold and the air.

    Returns:
        The candidates in front of the transducer whose path is clear, with their strengths. An
        echo too weak to be detected is still listed (its ``snr`` is below the detection limit).
    """
    origin = np.asarray(origin, dtype=np.float64).reshape(2)
    points, kinds, radii = _candidates(arena, origin)
    offsets = points - origin
    ranges = np.hypot(offsets[:, 0], offsets[:, 1])
    bearings = np.arctan2(offsets[:, 1], offsets[:, 0])
    off_axis = np.abs(wrap_angle(bearings - axis))
    ahead = (off_axis < math.pi / 2.0) & (ranges > 0.0)
    if ahead.any():
        reach = cast_rays(arena, origin[None, :], bearings[None, ahead])[0]
        ahead[ahead] = reach >= ranges[ahead] * (1.0 - VISIBILITY_TOLERANCE)
    ranges, kinds, radii, off_axis = ranges[ahead], kinds[ahead], radii[ahead], off_axis[ahead]

    gain = piston_directivity(off_axis, model.piston_radius_m, model.wavelength_m) ** 2
    amplitude = gain / (2.0 * ranges)
    cylinder = kinds == EchoKind.CYLINDER
    amplitude[cylinder] *= np.sqrt(radii[cylinder] / (radii[cylinder] + ranges[cylinder]))
    amplitude[kinds == EchoKind.CORNER] *= model.corner_gain
    edge = kinds == EchoKind.EDGE
    amplitude[edge] = gain[edge] * model.edge_strength_m / ranges[edge] ** 2
    amplitude *= 10.0 ** (-model.absorption_db_per_m * 2.0 * ranges / 20.0)
    return Echo(ranges, amplitude / model.threshold, kinds.astype(np.int64), off_axis)


def ping(
    arena: Arena,
    origin: ArrayLike,
    axis: float,
    model: TransducerModel,
    jitter_db: float = 0.0,
    timing_noise_m: float = 0.0,
) -> tuple[float, EchoKind | None]:
    """The range one ping reads: the earliest echo to cross the threshold.

    Each echo is delayed by the cycles its envelope needs to cross (:func:`detection`); a strong
    echo also takes one, which a calibrated offset removes, so a reading is
    ``range + (cycles - 1) wavelength / 2 + timing_noise_m``: a bias of 0 to 7 half-wavelengths
    (at most about 30 mm at 40 kHz for an 8-cycle burst). The random parts are arguments, so the
    caller decides how they are drawn.

    Args:
        arena: The arena.
        origin: ``(2,)`` the transducer's position.
        axis: The direction it points, in radians.
        model: The transducer.
        jitter_db: This ping's amplitude change in dB, applied to every echo.
        timing_noise_m: Added to the reading, in metres.

    Returns:
        ``(reading, kind)``, or ``(inf, None)`` when no echo is detected. The reading is not
        clipped to a sensor's limits.
    """
    found = echoes(arena, origin, axis, model)
    detected, cycles = detection(found.snr * 10.0 ** (jitter_db / 20.0), model)
    if not detected.any():
        return math.inf, None
    readings = found.ranges + (cycles - 1) * model.wavelength_m / 2.0
    first = int(np.argmin(np.where(detected, readings, np.inf)))
    return float(readings[first] + timing_noise_m), EchoKind(int(found.kinds[first]))
