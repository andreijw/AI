"""Airborne ultrasound for a pulse-echo range sensor: the speed of sound, absorption, a piston's
directivity, and threshold detection of a short tone burst.

The figures default to an HC-SR04 module (:data:`HC_SR04_MODEL`): two 16 mm open transducers at
40 kHz and an 8-cycle burst. Each constant below says where it comes from. **Datasheet** is the
ElecFreaks HC-SR04 datasheet (https://cdn.sparkfun.com/datasheets/Sensors/Proximity/HCSR04.pdf);
**ISO 9613-1** is ISO 9613-1:1993, *Acoustics: attenuation of sound during propagation outdoors,
part 1*; a **placeholder** is a value no source pins for this module, a stated assumption until
readings from a real sensor are fitted.

| Constant | Value | Source |
| :--- | :--- | :--- |
| Carrier frequency | 40 kHz | Datasheet; 40.0 +- 1.0 kHz in the 40T/R-16 transducer datasheet |
| Burst | 8 cycles | Datasheet |
| Speed of sound | ideal-gas mixture of dry air and water vapour | Derived below; agrees with Cramer (1993) within 0.1 % from 0 to 30 C |
| Saturation vapour pressure | ISO 9613-1 Annex B | ISO 9613-1 |
| Absorption | ISO 9613-1 eq. (5) | ISO 9613-1 (the standard says the formula extends to ultrasound) |
| Piston radius | 8 mm | Placeholder: the 16 mm is the housing, and the radiating diaphragm may be smaller |
| Directivity law | baffled circular piston, 2 J1(x) / x | Placeholder model (Kinsler et al., *Fundamentals of Acoustics*): an open, meshed transducer is not a baffled piston |
| Q | 10 | Placeholder, from the transducer datasheet's 4.0 kHz (transmitter) and 3.5 kHz (receiver) bandwidths at an unstated level |
| Detection range R0 | 4.5 m | Placeholder: an on-axis plane's echo reaches the threshold here at steady state; the 8-cycle burst's envelope reaches only 0.919 of steady state, so a ping loses an on-axis plane beyond about 4.34 m. The datasheet gives 4 m for a smooth target of at least 0.5 m^2 |
| Amplitude jitter | 1 dB | Placeholder |
| Concave corner gain | 1 | Placeholder: a perfect dihedral retro-reflector, as a plane |
| Convex edge strength | 0.05 m | Placeholder: an edge 1 m away echoes 20 dB under a plane there |

The speed of sound: dry air (molar mass 28.9647 g/mol, Picard et al. 2008; heat-capacity ratio 1.4)
and water vapour (18.01528 g/mol, Cv = 3 R) are mixed by the vapour's mole fraction, and
``c = sqrt(gamma R T / M)`` (Bohn 1988's approach). Dry air at 20 C gives 343.2 m/s, ISO 9613-1's
reference value.
"""

import math
from dataclasses import dataclass, fields

import numpy as np
from numpy.typing import ArrayLike

from rl_navigation.sim.geometry import FloatArray

GAS_CONSTANT = 8.314462618  # J/(mol K), CODATA 2018
DRY_AIR_MOLAR_MASS = 28.9647e-3  # kg/mol, CIPM-2007 (Picard et al. 2008)
WATER_MOLAR_MASS = 18.01528e-3  # kg/mol
DRY_AIR_GAMMA = 1.4  # diatomic ideal gas
WATER_CV_OVER_R = 3.0  # water vapour near room temperature: 3 translational + 3 rotational halves
ZERO_CELSIUS = 273.15  # K
REFERENCE_PRESSURE_KPA = 101.325  # ISO 9613-1's reference atmosphere
REFERENCE_TEMPERATURE = 293.15  # K, ISO 9613-1's T0
TRIPLE_POINT = 273.16  # K, ISO 9613-1 Annex B's T01
DB_PER_NEPER = 8.686  # ISO 9613-1 eq. (5)'s factor


def _vapour_mole_fraction(
    temperature_c: float, relative_humidity: float, pressure_kpa: float
) -> float:
    """Mole fraction of water vapour (ISO 9613-1 Annex B: saturation pressure over 101.325 kPa is
    ``10^C`` with ``C = -6.8346 (T01 / T)^1.261 + 4.6151``)."""
    kelvin = temperature_c + ZERO_CELSIUS
    saturation = 10.0 ** (-6.8346 * (TRIPLE_POINT / kelvin) ** 1.261 + 4.6151)
    return relative_humidity / 100.0 * saturation * REFERENCE_PRESSURE_KPA / pressure_kpa


def speed_of_sound(
    temperature_c: float,
    relative_humidity: float = 50.0,
    pressure_kpa: float = REFERENCE_PRESSURE_KPA,
) -> float:
    """The speed of sound in moist air, in m/s, from an ideal-gas mixture (the module docstring).

    Args:
        temperature_c: Air temperature in degrees Celsius.
        relative_humidity: Relative humidity in percent, 0 to 100.
        pressure_kpa: Air pressure in kPa; it matters only through the vapour's mole fraction.

    Returns:
        The speed in m/s: 343.2 in dry air at 20 C, 343.9 at 50 % RH. A 1 C error at 20 C is 0.18 %.
    """
    h = _vapour_mole_fraction(temperature_c, relative_humidity, pressure_kpa)
    molar_mass = (1.0 - h) * DRY_AIR_MOLAR_MASS + h * WATER_MOLAR_MASS
    cv = (1.0 - h) / (DRY_AIR_GAMMA - 1.0) + h * WATER_CV_OVER_R  # in units of R
    gamma = (cv + 1.0) / cv
    return math.sqrt(gamma * GAS_CONSTANT * (temperature_c + ZERO_CELSIUS) / molar_mass)


def absorption_db_per_m(
    frequency_hz: float,
    temperature_c: float,
    relative_humidity: float = 50.0,
    pressure_kpa: float = REFERENCE_PRESSURE_KPA,
) -> float:
    """Atmospheric absorption of a pure tone in dB/m, ISO 9613-1 eq. (5): classical and rotational
    absorption plus the vibrational relaxation of oxygen and nitrogen.

    Args:
        frequency_hz: The tone's frequency in Hz.
        temperature_c: Air temperature in degrees Celsius.
        relative_humidity: Relative humidity in percent.
        pressure_kpa: Air pressure in kPa.

    Returns:
        The attenuation coefficient: 1.32 dB/m at 40 kHz, 20 C and 50 % RH; one way, so an echo
        from ``r`` metres loses ``2 r`` times this.
    """
    kelvin = temperature_c + ZERO_CELSIUS
    ratio_t = kelvin / REFERENCE_TEMPERATURE
    ratio_p = pressure_kpa / REFERENCE_PRESSURE_KPA
    h = 100.0 * _vapour_mole_fraction(temperature_c, relative_humidity, pressure_kpa)  # in %
    f_oxygen = ratio_p * (24.0 + 4.04e4 * h * (0.02 + h) / (0.391 + h))
    f_nitrogen = (
        ratio_p * ratio_t**-0.5 * (9.0 + 280.0 * h * math.exp(-4.170 * (ratio_t ** (-1 / 3) - 1.0)))
    )
    f2 = frequency_hz * frequency_hz
    return (
        DB_PER_NEPER
        * f2
        * (
            1.84e-11 / ratio_p * ratio_t**0.5
            + ratio_t**-2.5
            * (
                0.01275 * math.exp(-2239.1 / kelvin) / (f_oxygen + f2 / f_oxygen)
                + 0.1068 * math.exp(-3352.0 / kelvin) / (f_nitrogen + f2 / f_nitrogen)
            )
        )
    )


# Abramowitz and Stegun 9.4.4 (|x| <= 3, x^-1 J1(x), |error| < 1.3e-8) and 9.4.6 (x >= 3,
# J1 = x^-1/2 f1 cos(theta1), |error| < 4e-8 in f1 and 9e-8 in theta1).
_J1_SMALL = (0.5, -0.56249985, 0.21093573, -0.03954289, 0.00443319, -0.00031761, 0.00001109)
_J1_F1 = (0.79788456, 0.00000156, 0.01659667, 0.00017105, -0.00249511, 0.00113653, -0.00020033)
_J1_THETA1 = (-2.35619449, 0.12499612, 0.00005650, -0.00637879, 0.00074348, 0.00079824, -0.00029166)


def _j1_over_x(x: FloatArray) -> FloatArray:
    """``J1(x) / x``, finite at 0 (where it is 1/2)."""
    ax = np.abs(x)
    small = ax <= 3.0
    y = (np.minimum(ax, 3.0) / 3.0) ** 2
    series = np.polynomial.polynomial.polyval(y, _J1_SMALL)
    z = 3.0 / np.maximum(ax, 3.0)
    f1 = np.polynomial.polynomial.polyval(z, _J1_F1)
    theta1 = np.maximum(ax, 3.0) + np.polynomial.polynomial.polyval(z, _J1_THETA1)
    large = f1 * np.cos(theta1) / np.maximum(ax, 3.0) ** 1.5
    result: FloatArray = np.where(small, series, large)
    return result


def bessel_j1(x: ArrayLike) -> FloatArray:
    """The Bessel function of the first kind of order one, to about 1e-7 (Abramowitz and Stegun
    9.4.4 and 9.4.6; NumPy has none, and SciPy is not a dependency).

    Args:
        x: Arguments, any shape.

    Returns:
        ``J1(x)``, of the same shape.
    """
    values = np.asarray(x, dtype=np.float64)
    result: FloatArray = values * _j1_over_x(values)
    return result


def piston_directivity(theta: ArrayLike, radius_m: float, wavelength_m: float) -> FloatArray:
    """One-way pressure directivity of a baffled circular piston, ``|2 J1(x) / x|`` with
    ``x = (2 pi radius / wavelength) sin(theta)``: 1 on axis, 0 at ``x = 3.8317``.

    A pulse-echo sensor transmits and receives through the same pattern, so its echo scales as the
    square. A 16 mm piston at 40 kHz (``k a = 5.85``) is 6 dB down two-way at 16.0 degrees.

    Args:
        theta: Angles off the axis in radians, any shape.
        radius_m: The piston's radius in metres.
        wavelength_m: The wavelength in metres.

    Returns:
        The directivity, of ``theta``'s shape, in ``[0, 1]``.
    """
    x = 2.0 * math.pi * radius_m / wavelength_m * np.sin(np.asarray(theta, dtype=np.float64))
    result: FloatArray = np.abs(2.0 * _j1_over_x(x))
    return result


@dataclass(frozen=True)
class TransducerModel:
    """A pulse-echo transducer, the burst it sends and the threshold it detects with.

    The constants and their sources are in the module docstring; the defaults are the HC-SR04's.

    Args:
        frequency_hz: Carrier frequency (datasheet).
        burst_cycles: Cycles in each burst (datasheet).
        piston_radius_m: Radius of the equivalent piston (placeholder).
        q_factor: Quality factor of the transducer pair, setting how fast the received envelope
            rises (placeholder).
        detection_range_m: R0, where an on-axis plane's echo reaches the threshold at steady state
            (placeholder). The burst stops before steady state, so a ping detects such a plane only to
            about 0.96 R0 (4.34 m for the default Q and burst).
        amplitude_jitter_db: Standard deviation of a ping's echo amplitude in dB, for callers that
            draw it (placeholder).
        corner_gain: A concave corner's echo relative to a plane's at the same range
            (placeholder).
        edge_strength_m: A convex edge's echo is ``D^2 edge_strength / r^2`` against a plane's
            ``D^2 / (2 r)`` (placeholder).
        temperature_c: Air temperature for the speed of sound and absorption.
        relative_humidity: Relative humidity in percent.

    Raises:
        ValueError: A frequency, cycle count, radius, Q or detection range that is not positive, a
            negative jitter, gain or edge strength, or a humidity outside ``[0, 100]``.
    """

    frequency_hz: float = 40e3
    burst_cycles: int = 8
    piston_radius_m: float = 0.008
    q_factor: float = 10.0
    detection_range_m: float = 4.5
    amplitude_jitter_db: float = 1.0
    corner_gain: float = 1.0
    edge_strength_m: float = 0.05
    temperature_c: float = 20.0
    relative_humidity: float = 50.0

    def __post_init__(self) -> None:
        positive = (
            "frequency_hz",
            "burst_cycles",
            "piston_radius_m",
            "q_factor",
            "detection_range_m",
        )
        non_negative = ("amplitude_jitter_db", "corner_gain", "edge_strength_m")
        for item in fields(self):
            value = getattr(self, item.name)
            if item.name in positive and not value > 0:
                raise ValueError(f"TransducerModel {item.name} must be positive, got {value}.")
            if item.name in non_negative and not value >= 0:
                raise ValueError(f"TransducerModel {item.name} must be at least 0, got {value}.")
        if not 0.0 <= self.relative_humidity <= 100.0:
            raise ValueError(
                f"TransducerModel relative_humidity must be in [0, 100], got "
                f"{self.relative_humidity}."
            )

    @property
    def speed_of_sound(self) -> float:
        """The speed of sound in m/s at the model's temperature and humidity."""
        return speed_of_sound(self.temperature_c, self.relative_humidity)

    @property
    def wavelength_m(self) -> float:
        """The carrier's wavelength in metres; one cycle late is half of it in range."""
        return self.speed_of_sound / self.frequency_hz

    @property
    def absorption_db_per_m(self) -> float:
        """Absorption at the carrier frequency in dB/m (ISO 9613-1)."""
        return absorption_db_per_m(self.frequency_hz, self.temperature_c, self.relative_humidity)

    @property
    def envelope_time_constant_s(self) -> float:
        """``tau = Q / (pi f)``: the received envelope rises as ``1 - exp(-t / tau)``."""
        return self.q_factor / (math.pi * self.frequency_hz)

    @property
    def threshold(self) -> float:
        """The detection threshold, in the units of an echo's amplitude: an on-axis plane's echo at
        ``detection_range_m``, ``10^(-alpha 2 R0 / 20) / (2 R0)``."""
        r0 = self.detection_range_m
        return float(10.0 ** (-self.absorption_db_per_m * 2.0 * r0 / 20.0) / (2.0 * r0))


HC_SR04_MODEL = TransducerModel()


def detection(snr: ArrayLike, model: TransducerModel) -> tuple[np.ndarray, np.ndarray]:
    """Whether each echo crosses the threshold during the burst, and on which cycle.

    The received envelope rises as ``A (1 - exp(-t / tau))``; it crosses the threshold at
    ``t* = -tau ln(1 - 1 / snr)``, and the comparator fires on the next carrier peak, so the
    crossing counts as cycle ``ceil(t* f)``, at least 1. After ``burst_cycles`` the envelope stops
    rising: an echo whose peak ``1 - exp(-cycles / (f tau))`` times ``snr`` stays under 1 is never
    detected.

    Args:
        snr: Each echo's steady-state amplitude over the threshold (linear), any shape.
        model: The transducer.

    Returns:
        ``(detected, cycles)``: booleans, and the crossing cycle (0 where not detected).
    """
    ratio = np.asarray(snr, dtype=np.float64)
    tau = model.envelope_time_constant_s
    peak = 1.0 - math.exp(-model.burst_cycles / (model.frequency_hz * tau))
    detected = ratio * peak >= 1.0
    with np.errstate(divide="ignore", invalid="ignore"):
        crossing = -tau * np.log1p(-1.0 / np.where(detected, ratio, 2.0))
    cycles = np.maximum(np.ceil(crossing * model.frequency_hz), 1.0).astype(np.int64)
    return detected, np.where(detected, cycles, 0)
