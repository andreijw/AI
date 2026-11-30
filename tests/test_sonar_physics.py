"""rl_navigation.sim.ultrasound: the speed of sound, absorption, directivity and threshold detection."""

import math

import numpy as np
import pytest

from rl_navigation.sim.ultrasound import (
    HC_SR04_MODEL,
    TransducerModel,
    absorption_db_per_m,
    bessel_j1,
    detection,
    piston_directivity,
    speed_of_sound,
)


def cramer_1993(temperature_c: float, relative_humidity: float) -> float:
    """Cramer (1993), J. Acoust. Soc. Am. 93(5), 2510, eq. (15) and Table III, at 101.325 kPa and 314
    ppm CO2, with his saturation pressure and enhancement factor: an independent reference.

    Coefficients as reproduced by pyfar's ``speed_of_sound_cramer`` (Table III).
    """
    a = [331.5024, 0.603055, -0.000528, 51.471935, 0.1495874, -0.000782, -1.82e-7, 3.73e-8,
         -2.93e-10, -85.20931, -0.228525, 5.91e-5, -2.835149, -2.15e-13, 29.179762, 0.000486]  # fmt: skip
    t, p, xc = temperature_c, 101325.0, 314e-6
    kelvin = t + 273.15
    saturation = math.exp(1.2811805e-5 * kelvin**2 - 1.9509874e-2 * kelvin + 34.04926034
                          - 6.3536311e3 / kelvin)  # fmt: skip
    enhancement = 1.00062 + 3.14e-8 * p + 5.6e-7 * t * t
    xw = relative_humidity / 100.0 * enhancement * saturation / p
    return (a[0] + a[1] * t + a[2] * t * t + (a[3] + a[4] * t + a[5] * t * t) * xw
            + (a[6] + a[7] * t + a[8] * t * t) * p + (a[9] + a[10] * t + a[11] * t * t) * xc
            + a[12] * xw * xw + a[13] * p * p + a[14] * xc * xc + a[15] * xw * p * xc)  # fmt: skip


def test_speed_of_sound_in_dry_air_at_0_c_is_331_3():
    # Textbook value for dry air at 0 C (ISO 9613-1's 343.2 m/s at 20 C scaled by sqrt(273.15/293.15)
    # is 331.29).
    assert speed_of_sound(0.0, relative_humidity=0.0) == pytest.approx(331.3, abs=0.2)


@pytest.mark.parametrize("temperature_c", [-10.0, 0.0, 10.0, 30.0, 40.0])
def test_dry_air_scales_as_the_square_root_of_absolute_temperature(temperature_c):
    # ISO 9613-1 eq. (A.5): c = 343.2 sqrt(T / 293.15) for dry air.
    expected = speed_of_sound(20.0, 0.0) * math.sqrt((temperature_c + 273.15) / 293.15)
    assert speed_of_sound(temperature_c, 0.0) == pytest.approx(expected, rel=1e-9), (
        "In dry air the speed of sound should scale exactly as sqrt(T)."
    )
    assert speed_of_sound(20.0, 0.0) == pytest.approx(343.2, abs=0.1)


@pytest.mark.parametrize("temperature_c", [0.0, 10.0, 20.0, 30.0])
@pytest.mark.parametrize("relative_humidity", [0.0, 50.0, 100.0])
def test_speed_of_sound_agrees_with_cramer_1993_within_0_1_percent(
    temperature_c, relative_humidity
):
    ours = speed_of_sound(temperature_c, relative_humidity)
    assert ours == pytest.approx(cramer_1993(temperature_c, relative_humidity), rel=1e-3)


def test_humidity_raises_the_speed_of_sound_monotonically():
    for temperature_c in (5.0, 20.0, 35.0):
        speeds = [speed_of_sound(temperature_c, rh) for rh in np.linspace(0.0, 100.0, 11)]
        assert np.all(np.diff(speeds) > 0.0), "Moist air is lighter, so sound should be faster."
    # At 20 C dry to saturated air adds about 0.37 % (Cramer: +1.25 m/s).
    assert speed_of_sound(20.0, 100.0) - speed_of_sound(20.0, 0.0) == pytest.approx(1.27, abs=0.05)


def test_speed_of_sound_falls_with_pressure_only_through_the_vapour_fraction():
    # At a fixed relative humidity a lower pressure means a larger vapour mole fraction.
    assert speed_of_sound(20.0, 0.0, pressure_kpa=90.0) == pytest.approx(speed_of_sound(20.0, 0.0))
    assert speed_of_sound(20.0, 50.0, pressure_kpa=90.0) > speed_of_sound(20.0, 50.0)


def test_absorption_at_40_khz_matches_the_iso_9613_1_formula():
    # ISO 9613-1 eq. (5) at 40 kHz, 20 C, 50 % RH, 101.325 kPa: 1.32 dB/m (the plan's walk, from an
    # independent script).
    assert absorption_db_per_m(40e3, 20.0, 50.0) == pytest.approx(1.32, abs=0.01)


def test_absorption_grows_as_frequency_squared_at_low_frequency():
    # Below both relaxation frequencies every term of eq. (5) goes as f^2.
    ratio = absorption_db_per_m(2.0, 20.0, 50.0) / absorption_db_per_m(1.0, 20.0, 50.0)
    assert ratio == pytest.approx(4.0, rel=1e-3)
    freqs = [1e3, 4e3, 10e3, 40e3, 80e3]
    alphas = [absorption_db_per_m(f, 20.0, 50.0) for f in freqs]
    assert np.all(np.diff(alphas) > 0.0) and alphas[0] > 0.0


def test_absorption_shows_the_nitrogen_and_oxygen_relaxations():
    # Each relaxation adds f^2 / (f_r + f^2 / f_r), so absorption over f^2 steps down around each
    # relaxation frequency: nitrogen's near 300 Hz and oxygen's near 30 kHz at 20 C, 50 % RH.
    per_f2 = {f: absorption_db_per_m(f, 20.0, 50.0) / f**2 for f in (10.0, 1e3, 3e3, 1e5)}
    assert per_f2[10.0] > 5.0 * per_f2[1e3], "The nitrogen relaxation should show below 1 kHz."
    assert per_f2[3e3] > 5.0 * per_f2[1e5], "The oxygen relaxation should show above 3 kHz."


def test_absorption_at_40_khz_peaks_with_humidity_at_fixed_temperature():
    # The oxygen relaxation frequency rises with humidity and passes 40 kHz: absorption first rises
    # and then falls (walk: 0.78, 1.32, 1.23 dB/m at 20, 50, 80 % RH).
    low, mid, high = (absorption_db_per_m(40e3, 20.0, rh) for rh in (20.0, 50.0, 80.0))
    assert low < mid and high < mid


@pytest.mark.parametrize("x", [0.0, 0.5, 1.0, 1.8412, 2.9, 3.0, 3.1, 3.8317, 5.0, 7.0156, 12.0])
def test_bessel_j1_matches_its_integral_representation(x):
    # J1(x) = (1/pi) int_0^pi cos(t - x sin t) dt, evaluated on a fine grid.
    t = np.linspace(0.0, math.pi, 20001)
    expected = np.trapezoid(np.cos(t - x * np.sin(t)), t) / math.pi
    assert bessel_j1(np.array([x]))[0] == pytest.approx(expected, abs=1e-7)


def test_bessel_j1_is_odd():
    x = np.linspace(0.1, 10.0, 7)
    np.testing.assert_allclose(bessel_j1(-x), -bessel_j1(x), atol=1e-15)


def test_piston_directivity_is_one_on_axis_and_null_at_the_first_zero():
    radius, wavelength = 0.008, 0.008597
    ka = 2.0 * math.pi * radius / wavelength
    assert piston_directivity(np.array([0.0]), radius, wavelength)[0] == pytest.approx(1.0)
    first_null = math.asin(3.8317 / ka)  # J1's first zero
    assert piston_directivity(np.array([first_null]), radius, wavelength)[0] < 1e-4


def test_the_16_mm_piston_is_6_db_down_two_way_at_16_degrees():
    # Two-way -6 dB is one-way 0.7071: 2 J1(x)/x = 0.7071 at x = 1.6163, and ka = 5.847, so
    # theta = asin(1.6163 / 5.847) = 16.05 degrees.
    d = piston_directivity(np.radians([16.05]), 0.008, 0.008597)[0]
    assert d * d == pytest.approx(0.5, abs=2e-3)


def test_piston_directivity_falls_off_axis_within_the_main_lobe():
    theta = np.radians(np.linspace(0.0, 40.0, 41))
    d = piston_directivity(theta, 0.008, 0.008597)
    assert np.all(np.diff(d) < 0.0)


def test_hc_sr04_model_derives_its_acoustics_from_temperature_and_humidity():
    model = HC_SR04_MODEL
    assert model.frequency_hz == 40e3 and model.burst_cycles == 8
    assert model.speed_of_sound == pytest.approx(speed_of_sound(20.0, 50.0))
    assert model.wavelength_m == pytest.approx(model.speed_of_sound / 40e3)
    assert model.wavelength_m == pytest.approx(0.0086, abs=1e-4)
    # tau = Q / (pi f) = 10 / (pi 40 kHz) = 79.6 us.
    assert model.envelope_time_constant_s == pytest.approx(79.577e-6, rel=1e-4)
    assert model.absorption_db_per_m == pytest.approx(1.32, abs=0.01)


@pytest.mark.parametrize(
    "field, value",
    [
        ("frequency_hz", 0.0),
        ("burst_cycles", 0),
        ("piston_radius_m", -0.001),
        ("q_factor", 0.0),
        ("detection_range_m", 0.0),
        ("amplitude_jitter_db", -1.0),
        ("corner_gain", -0.1),
        ("edge_strength_m", -0.1),
        ("relative_humidity", 101.0),
    ],
)
def test_transducer_model_refuses_impossible_settings(field, value):
    with pytest.raises(ValueError, match=field):
        TransducerModel(**{field: value})


def test_detection_crosses_on_the_first_cycle_for_a_strong_echo():
    detected, cycles = detection(np.array([10 ** (30 / 20)]), HC_SR04_MODEL)
    assert detected[0] and cycles[0] == 1


def test_detection_delays_weaker_echoes_by_whole_cycles():
    # tau = 79.58 us. 10 dB: t* = -tau ln(1 - 1/3.162) = 30.3 us = 1.21 cycles of 25 us -> cycle 2.
    # 6 dB: t* = -tau ln(1 - 1/1.995) = 55.4 us = 2.21 cycles -> cycle 3.
    # 3 dB: t* = -tau ln(1 - 1/1.413) = 97.8 us = 3.91 cycles -> cycle 4.
    snr = 10 ** (np.array([10.0, 6.0, 3.0]) / 20)
    detected, cycles = detection(snr, HC_SR04_MODEL)
    assert detected.all()
    np.testing.assert_array_equal(cycles, [2, 3, 4])


def test_an_echo_under_the_burst_envelopes_peak_is_never_detected():
    # After 8 cycles the envelope reaches 1 - exp(-200 us / 79.58 us) = 0.919 of its steady state:
    # an echo 0.73 dB over the threshold at steady state never crosses it.
    peak = 1.0 - math.exp(-8 / 40e3 / HC_SR04_MODEL.envelope_time_constant_s)
    detected, cycles = detection(np.array([0.999 / peak, 1.001 / peak, 0.5, 0.0]), HC_SR04_MODEL)
    np.testing.assert_array_equal(detected, [False, True, False, False])
    assert cycles[1] == 8, "An echo just over the envelope's peak should cross on the last cycle."
    assert cycles[0] == cycles[2] == cycles[3] == 0


def test_the_detection_cycle_never_rises_as_the_echo_strengthens():
    rng = np.random.default_rng(3)
    snr = np.sort(10 ** (rng.uniform(-3.0, 60.0, 2000) / 20))
    detected, cycles = detection(snr, HC_SR04_MODEL)
    assert np.all(np.diff(detected.astype(int)) >= 0), "A stronger echo should stay detected."
    held = cycles[detected]
    assert np.all(np.diff(held) <= 0) and held.min() >= 1 and held.max() <= 8


def test_an_infinitely_strong_echo_still_takes_one_cycle():
    detected, cycles = detection(np.array([np.inf]), HC_SR04_MODEL)
    assert detected[0] and cycles[0] == 1
