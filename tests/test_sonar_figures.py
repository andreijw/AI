"""scripts/sonar_figures.py: the data behind the HC-SR04 figures in docs/learn/navigation/sim-and-sensors.md.

The figures are drawn from these data functions; each test pins a claim a caption makes, so the picture and
the page cannot drift apart. The pictures themselves are tested in tests/test_make_doc_media.py.
"""

import math
from collections import Counter

import numpy as np
import pytest

from rl_navigation.hardware.hcsr04_device import ECHO_LATENCY_NS, ECHO_TIMEOUT_NS
from rl_navigation.hardware.range_finder import Status
from rl_navigation.sim.echoes import EchoKind
from rl_navigation.sim.ultrasound import HC_SR04_MODEL
from tests.helpers import load_script

sonar_figures = load_script("sonar_figures")


@pytest.fixture(scope="module")
def cone():
    """The cone figure's data: a few thousand pings, so computed once for the tests that read it."""
    return sonar_figures.cone_data()


# --- the cone that narrows with range ------------------------------------------------------------


@pytest.mark.parametrize(("range_m", "page_deg"), [(1.0, 29.0), (3.0, 17.0), (4.0, 8.0)])
def test_the_main_lobe_edge_matches_the_pages_angles(range_m, page_deg):
    edge = sonar_figures.main_lobe_edge_deg(range_m)
    assert edge == pytest.approx(page_deg, abs=1.0), (
        f"sim-and-sensors.md says a wall answers out to about ±{page_deg:.0f}° at {range_m} m; "
        f"the figure's edge is {edge:.2f}°"
    )


def test_the_beam_pattern_is_6_db_down_two_way_at_16_degrees(cone):
    # The two-way amplitude is D^2 (out and back), so its level is 20 log10(D^2) = 40 log10(D); the page
    # and sim.ultrasound's docstring put that 6 dB down at 16.0°. One-way (20 log10 D) would be 22°.
    below = int(np.argmax(cone.pattern_db < -6.0))
    angle = np.interp(
        -6.0, cone.pattern_db[[below, below - 1]], cone.pattern_deg[[below, below - 1]]
    )
    assert angle == pytest.approx(16.0, abs=0.5), (
        f"the two-way beam pattern should cross -6 dB at 16°, as its caption says; it does at {angle:.2f}°"
    )


def test_the_main_lobe_edge_narrows_with_range(cone):
    assert np.all(np.diff(cone.edge_deg) < 0), (
        "the widest tilt at which a wall still answers should fall at every step out in range"
    )
    assert cone.edge_deg[-1] == 0.0, "past the on-axis limit nothing answers, so the edge is 0"


def test_a_side_lobe_answers_close_in_and_not_far_out(cone):
    # The piston's first null is near 40.8°: sin(theta) = 3.8317 / (k a). A wall tilted past it answers
    # through a side lobe only while the echo is strong, so close to the sensor.
    assert sonar_figures.first_null_deg() == pytest.approx(41.0, abs=0.5), "the caption: near 41°"
    past_null = cone.tilts_deg > sonar_figures.first_null_deg() + 1.0
    near = cone.ranges_m < 0.3
    assert cone.answers[np.ix_(near, past_null)].any(), (
        "under 0.3 m a wall tilted past the first null should still answer through a side lobe"
    )
    assert not cone.answers[np.ix_(cone.ranges_m > 1.0, past_null)].any(), (
        "beyond 1 m a side lobe is too weak to answer"
    )


# --- one ping's candidate echoes -----------------------------------------------------------------


def test_the_echo_list_reads_the_cylinder_off_axis_not_the_wall_on_it():
    data = sonar_figures.echoes_data()
    origin = np.array(sonar_figures.ORIGIN)
    assert data.axis_deg == 35.0

    # Along the 35° axis the ray from (1.2, 1.4) meets the top wall y = 3 at (3 - 1.4) / sin 35°.
    assert data.axis_reach == pytest.approx(1.6 / math.sin(math.radians(35.0)), abs=1e-9), (
        "the lidar along the axis should meet the top wall 2.79 m away"
    )
    # The cylinder at (2.9, 2.0), radius 0.25: its near point is hypot(1.7, 0.6) - 0.25 = 1.5528 m
    # away, at a bearing of atan2(0.6, 1.7) = 19.44°, so 15.56° off the axis.
    near = float(np.hypot(*(np.array([2.9, 2.0]) - origin)) - 0.25)
    off = 35.0 - math.degrees(math.atan2(0.6, 1.7))
    assert data.kind is EchoKind.CYLINDER, (
        f"the reading should be the cylinder's echo, got {data.kind}"
    )
    cylinder = data.found.kinds == EchoKind.CYLINDER
    assert data.found.ranges[cylinder][0] == pytest.approx(near, abs=1e-9)
    assert math.degrees(data.found.off_axis[cylinder][0]) == pytest.approx(off, abs=1e-9)
    cycles = (data.reading - near) / (HC_SR04_MODEL.wavelength_m / 2.0)
    assert cycles == pytest.approx(round(cycles), abs=1e-9) and 0 <= round(cycles) <= 7, (
        "a reading is the echo's range plus whole half-wavelengths of detection delay, at most 7"
    )
    assert data.reading < data.axis_reach, "the sonar reads nearer than what lies on its axis"
    level = 20.0 * np.log10(data.found.snr)
    # The top wall y = 3 echoes from the foot of its perpendicular, (1.2, 3): 1.6 m away, 90 - 35 = 55° off.
    wall = (data.found.kinds == EchoKind.PLANE) & np.isclose(data.found.ranges, 1.6)
    assert math.degrees(data.found.off_axis[wall][0]) == pytest.approx(55.0, abs=1e-9)
    assert -21.0 < level[wall][0] < -19.0, "the caption: the top wall's echo is about 20 dB under"
    crossing = data.found.kinds[level > 0.0].tolist()
    corner = (data.found.kinds == EchoKind.CORNER) & (level > 0.0)
    assert sorted(crossing) == [EchoKind.CYLINDER, EchoKind.CORNER], (
        "the caption: two echoes cross the threshold, the cylinder's and a corner's"
    )
    assert data.found.ranges[corner][0] == pytest.approx(3.2, abs=0.05), "the corner is 3.2 m away"


# --- the sweep -----------------------------------------------------------------------------------


def test_the_sweep_hears_the_cylinder_over_more_axes_than_it_covers():
    data = sonar_figures.sweep_data()
    # From (1.2, 1.4) the cylinder (centre 1.803 m away, radius 0.25) covers 2 asin(0.25 / 1.803) = 15.9°
    # of axes, the axes a lidar along the axis would hit it on.
    covered = 2.0 * math.degrees(math.asin(0.25 / math.hypot(1.7, 0.6)))
    heard = sum(kind is EchoKind.CYLINDER for kind in data.kinds)  # one axis per degree
    assert heard > 2 * covered, (
        f"the sonar should hear the cylinder over more than twice the {covered:.1f}° it covers "
        f"(its echo comes from off the axis); heard on {heard} axes"
    )
    heard_by = Counter("nothing" if kind is None else kind.name for kind in data.kinds)
    assert heard_by == {"PLANE": 179, "CORNER": 78, "CYLINDER": 36, "nothing": 67}, (
        "the sweep caption counts axes per kind: cylinder 36, corners 78, 67 hearing nothing"
    )


# --- the pins ------------------------------------------------------------------------------------


def _pulses(levels):
    """(rise, fall) pairs from a list of (time_ns, level) changes."""
    rises = [time for time, value in levels if value]
    falls = [time for time, value in levels[1:] if not value]
    return list(zip(rises, falls, strict=True))


def test_the_timing_figure_shows_the_levels_the_module_drove():
    data = sonar_figures.timing_data()

    assert data.echo[0][1] is False, "the low the module drives when it is wired should be recorded"
    pulses = _pulses(data.echo)
    assert len(pulses) == len(data.readings) == len(sonar_figures.TIMING_SCRIPT), (
        "one echo pulse per ping"
    )
    falls = [time for time, value in data.trigger if not value]
    trigger_falls = falls[1:]  # falls[0] is the initial low
    gaps_ms = np.diff(trigger_falls) / 1e6
    assert np.all(np.abs(gaps_ms - 60.0) < 0.1), f"the caption: pings 60 ms apart, got {gaps_ms}"
    for (rise, fall), reading, fell in zip(pulses, data.readings, trigger_falls, strict=True):
        assert rise - fell == ECHO_LATENCY_NS, (
            "the echo should rise a latency after the trigger falls"
        )
        assert fall - rise == reading.width_ns, (
            "each recorded pulse should be exactly the width the driver measured for that ping"
        )
    for reading, target in zip(data.readings, sonar_figures.TIMING_SCRIPT, strict=True):
        if target is not None:
            assert abs(reading.range_m - target) < 1e-6, (
                "the caption says each scripted target reads to within a micrometre"
            )
    silent = sonar_figures.TIMING_SCRIPT.index(None)
    assert data.readings[silent].status is Status.NO_ECHO
    assert pulses[silent][1] - pulses[silent][0] == ECHO_TIMEOUT_NS, (
        "with nothing to hear the module lowers the echo at its timeout"
    )


# --- the calibration -----------------------------------------------------------------------------


def test_the_calibration_figure_is_seeded_by_its_recipe():
    first, again, other = (sonar_figures.calibration_data(seed) for seed in (1, 1, 2))
    assert first.rows == again.rows, "the same seed should log the same pings"
    assert first.rows != other.rows, "a different seed should log different pings"


def test_the_calibration_caption_quotes_the_seed_1_fit():
    fit = sonar_figures.calibration_data(1).fit
    quoted = {
        "scale": (fit.scale, 4, 1.0, (1.0303, 1.0299, 1.0307)),
        "offset (mm)": (fit.offset_m, 1, 1e3, (11.6, 10.7, 12.4)),
        "noise (mm)": (fit.noise_std, 2, 1e3, (3.92, 3.64, 4.26)),
        "dropout (%)": (fit.dropout, 1, 1e2, (4.1, 2.4, 6.8)),
    }
    for name, (interval, digits, unit, caption) in quoted.items():
        shown = tuple(
            round(v * unit, digits) for v in (interval.value, interval.low, interval.high)
        )
        assert shown == caption, (
            f"sim-and-sensors.md quotes the {name} as {caption}; the fit gives {shown}"
        )
