"""rl_navigation.hardware.calibration: fitting an HC-SR04's scale, offset, noise and dropout from a log of
pings at measured distances, with 95 % intervals, on logs the simulated module and the real driver write."""

import math

import numpy as np
import pytest

from rl_navigation.hardware.calibration import (
    LogRow,
    calibrate,
    log_pings,
    main,
    read_log,
    render_report,
    write_log,
)
from rl_navigation.hardware.fake_gpio import FakeChip, VirtualClock
from rl_navigation.hardware.hcsr04 import HcSr04, HcSr04Settings
from rl_navigation.hardware.hcsr04_device import HcSr04Device, round_trip_ns
from rl_navigation.hardware.range_finder import Status
from rl_navigation.sim.ultrasound import speed_of_sound
from rl_navigation.stats import chi2_quantile, t_quantile

TRIGGER, ECHO = 23, 24
SETTINGS = HcSr04Settings(trigger=TRIGGER, echo=ECHO)
DISTANCES = (0.5, 1.5, 3.0)
TRUTH = {"scale": 1.012, "offset_m": -0.006, "noise_std": 0.004, "dropout": 0.05}


class Target:
    """A target at ``distance_m`` that the module sees with a known response: it answers with
    probability ``1 - dropout``, at ``scale * distance + offset`` plus Gaussian noise ``noise_std``
    (times ``distance`` with ``grow``)."""

    def __init__(self, rng, scale, offset_m, noise_std, dropout, grow=False):
        self.rng, self.scale, self.offset_m = rng, scale, offset_m
        self.noise_std, self.dropout, self.grow = noise_std, dropout, grow
        self.distance_m = 1.0

    def round_trip_ns(self, time_ns):
        if self.rng.random() < self.dropout:
            return None
        sigma = self.noise_std * (self.distance_m if self.grow else 1.0)
        seen = self.scale * self.distance_m + self.offset_m + sigma * self.rng.standard_normal()
        return round_trip_ns(seen, speed_of_sound(20.0, 50.0))


def simulated_log(per_distance, seed=1, distances=DISTANCES, grow=False, **truth):
    """A calibration log written through the real driver on the fake chip and the simulated module."""
    values = {**TRUTH, **truth}
    target = Target(
        np.random.default_rng(seed),
        values["scale"],
        values["offset_m"],
        values["noise_std"],
        values["dropout"],
        grow,
    )
    chip = FakeChip(VirtualClock())
    HcSr04Device(chip, TRIGGER, ECHO, target)
    rows = []
    with HcSr04(chip, chip.clock, SETTINGS) as sonar:
        for distance in distances:
            target.distance_m = distance
            rows += log_pings(sonar, distance, per_distance)
    return rows


def width_ns(range_m):
    return round_trip_ns(range_m, speed_of_sound(20.0, 50.0))


def row(distance, measured=None, status=Status.OK, incidence=0.0):
    width = None if measured is None else width_ns(measured)
    return LogRow(distance, incidence, 20.0, 50.0, width, status)


# --- Recovering known parameters -----------------------------------------------------------------


def fitted(fit):
    """The four fitted quantities by the names ``TRUTH`` uses."""
    return {
        "scale": fit.scale,
        "offset_m": fit.offset_m,
        "noise_std": fit.noise_std,
        "dropout": fit.dropout,
    }


@pytest.mark.parametrize("per_distance", [200, 1000])
def test_the_fit_recovers_each_true_parameter_inside_its_95_percent_interval(per_distance):
    fit = calibrate(simulated_log(per_distance))
    for name, interval in fitted(fit).items():
        assert interval.low <= TRUTH[name] <= interval.high, (
            f"With {per_distance} pings a distance, the true {name} {TRUTH[name]} should lie in its "
            f"95 % interval [{interval.low:.6f}, {interval.high:.6f}]."
        )


def test_intervals_narrow_as_one_over_root_n():
    fits = {n: calibrate(simulated_log(n, seed=3)) for n in (50, 200, 1000)}
    for name in ("scale", "offset_m", "noise_std", "dropout"):
        # A Wilson interval's width goes as sqrt(p (1 - p) / n), and p's estimate moves between the
        # logs, so the dropout's width is compared at its own estimate (seeds 0 to 99 all pass).
        widths = {
            n: (fitted(fits[n])[name].high - fitted(fits[n])[name].low)
            / (
                math.sqrt(fits[n].dropout.value * (1.0 - fits[n].dropout.value))
                if name == "dropout"
                else 1.0
            )
            for n in fits
        }
        for small, large in [(50, 200), (200, 1000)]:
            expected = math.sqrt(large / small)
            ratio = widths[small] / widths[large]
            assert ratio == pytest.approx(expected, rel=0.2), (
                f"The {name} interval from {small} to {large} pings a distance should narrow by "
                f"sqrt({large}/{small}) = {expected:.2f}; it narrowed by {ratio:.2f}."
            )


def test_the_suggested_driver_settings_undo_the_fitted_response():
    fit = calibrate(simulated_log(400, seed=5))
    settings = HcSr04Settings(
        trigger=TRIGGER, echo=ECHO, scale=fit.settings_scale, offset_m=fit.settings_offset_m
    )
    target = Target(np.random.default_rng(6), **{**TRUTH, "noise_std": 0.0, "dropout": 0.0})
    target.distance_m = 2.0
    chip = FakeChip(VirtualClock())
    HcSr04Device(chip, TRIGGER, ECHO, target)
    reading = HcSr04(chip, chip.clock, settings).measure()
    assert reading.range_m == pytest.approx(2.0, abs=2e-3), (
        "Driver settings scale = 1 / s and offset_m = -o / s turn the response s d + o back into d."
    )


# --- The arithmetic, by hand ---------------------------------------------------------------------


def test_scale_offset_and_noise_by_hand():
    # Measured 1.02, 2.00 and 3.04 at 1, 2 and 3 m: slope 1.01, intercept 0.0 (mean 2.02 at 2 m);
    # residuals 0.01, -0.02, 0.01, so s^2 = 0.0006 / (3 - 2).
    fit = calibrate([row(1.0, 1.02), row(2.0, 2.00), row(3.0, 3.04)])
    assert fit.scale.value == pytest.approx(1.01, abs=1e-6)
    assert fit.offset_m.value == pytest.approx(0.0, abs=1e-6)
    assert fit.noise_std.value == pytest.approx(math.sqrt(0.0006), rel=1e-4)
    assert (fit.scale.readings, fit.residual_dof) == (3, 1), (
        "Two parameters from three readings leave one."
    )
    assert fit.scale.low is None and fit.scale.high is None, (
        "One residual degree of freedom is too few for a t interval (t_quantile needs three)."
    )


def test_the_interval_uses_t_with_n_minus_2_degrees_of_freedom():
    # Five readings at each of two distances: 10 readings, 8 residual degrees of freedom.
    rows = [row(1.0, 1.0 + e) for e in (-0.002, 0.001, 0.0, 0.002, -0.001)]
    rows += [row(3.0, 3.0 + e) for e in (0.001, -0.002, 0.002, 0.0, -0.001)]
    fit = calibrate(rows)
    assert fit.residual_dof == 8
    residual_sd = fit.noise_std.value
    sxx = 10 * 1.0  # five at -1 and five at +1 around the mean distance 2
    half = t_quantile(0.975, 8) * residual_sd / math.sqrt(sxx)
    assert fit.scale.high - fit.scale.value == pytest.approx(half, rel=1e-9)
    # The intercept's: s sqrt(1/n + mean^2 / Sxx) = s sqrt(1/10 + 4/10).
    offset_half = t_quantile(0.975, 8) * residual_sd * math.sqrt(0.1 + 0.4)
    assert fit.offset_m.high - fit.offset_m.value == pytest.approx(offset_half, rel=1e-9)


def test_the_noise_interval_is_chi_square_at_95_percent():
    # Six readings at each of two distances: 12 readings, 10 residual degrees of freedom.
    errors = (-0.003, 0.001, 0.002, -0.001, 0.0, 0.001)
    rows = [row(1.0, 1.0 + e) for e in errors] + [row(3.0, 3.0 - e) for e in errors]
    fit = calibrate(rows)
    assert fit.residual_dof == 10
    sd = fit.noise_std.value
    assert fit.noise_std.low == pytest.approx(
        sd * math.sqrt(10 / chi2_quantile(0.975, 10)), rel=1e-12
    )
    assert fit.noise_std.high == pytest.approx(
        sd * math.sqrt(10 / chi2_quantile(0.025, 10)), rel=1e-12
    )


def test_the_driver_settings_invert_the_response_exactly():
    # Measured 2 d + 0.1: the driver must scale by 1/2 and add -0.1/2 = -0.05.
    fit = calibrate([row(d, 2.0 * d + 0.1) for d in (1.0, 1.5, 2.0)])
    assert (fit.settings_scale, fit.settings_offset_m) == (
        pytest.approx(0.5, abs=1e-6),
        pytest.approx(-0.05, abs=1e-6),
    )


def test_the_dropout_interval_is_wilsons_at_95_percent():
    rows = [row(1.0, 1.0)] * 18 + [row(1.0, status=Status.NO_ECHO)] * 2
    rows += [row(2.0, 2.0)] * 20
    fit = calibrate(rows)
    near = fit.distances[0]
    # Wilson 95 % for 2 of 20: 0.0279 to 0.3010.
    assert (near.dropout.low, near.dropout.high) == (
        pytest.approx(0.0279, abs=1e-4),
        pytest.approx(0.3010, abs=1e-4),
    )
    assert fit.dropout.value == pytest.approx(2 / 40)


# --- Edge cases ----------------------------------------------------------------------------------


def test_a_distance_where_every_ping_is_lost_reports_full_dropout_and_no_range():
    rows = simulated_log(60, seed=2, distances=(0.5, 1.5)) + [row(3.0, status=Status.NO_ECHO)] * 30
    fit = calibrate(rows)
    far = fit.distances[-1]
    assert (far.distance_m, far.dropout.value, far.ok) == (3.0, 1.0, 0)
    assert far.mean_m is None and far.noise is None


def test_a_log_at_one_distance_cannot_separate_scale_from_offset():
    with pytest.raises(ValueError, match="two or more distances"):
        calibrate(simulated_log(50, distances=(1.0,)))


def test_faults_are_counted_apart_from_dropout():
    rows = [row(1.0, 1.0)] * 20 + [row(2.0, 2.0)] * 20
    rows += [row(1.0, status=Status.STUCK)] * 3 + [row(2.0, status=Status.OVERFLOW)]
    rows += [row(2.0, status=Status.NO_RESPONSE)] * 2
    fit = calibrate(rows)
    assert fit.dropout.value == 0.0, (
        "A stuck line or an overflow is not the target failing to echo."
    )
    assert fit.faults == {"stuck": 3, "overflow": 1, "no_response": 2}


def test_noise_needs_ten_degrees_of_freedom_at_a_distance():
    rows = [row(1.0, 1.0 + 0.001 * k) for k in range(8)] + [
        row(2.0, 2.0 + 0.001 * k) for k in range(11)
    ]
    fit = calibrate(rows)
    near, far = fit.distances
    assert near.noise.low is None and near.noise.high is None, (
        "Eight readings leave seven degrees of freedom: too few for the chi-square interval."
    )
    assert far.noise.low is not None, "Eleven readings leave ten: enough."
    # The spread about the mean with n - 1: 0.001 times the sample sd of 0 to 10, sqrt(11).
    assert far.noise.value == pytest.approx(0.001 * math.sqrt(11.0), rel=1e-4)


def test_readings_at_an_angle_are_set_aside():
    rows = [row(1.0, 1.0), row(2.0, 2.0), row(3.0, 3.0), row(2.0, 2.3, incidence=20.0)]
    fit = calibrate(rows)
    assert fit.set_aside == 1
    assert fit.scale.value == pytest.approx(1.0, abs=1e-6), (
        "The 2.3 m reading at 20 degrees is not fitted."
    )


def test_noise_variation_cannot_be_judged_with_fewer_than_two_intervals():
    rows = [row(1.0, 1.0 + 0.001 * k) for k in range(12)] + [
        row(2.0, 2.0 + 0.001 * k) for k in range(5)
    ]
    fit = calibrate(rows)
    assert fit.noise_varies is None, "One distance with a noise interval cannot show a trend."
    assert "cannot tell" in render_report(fit)


@pytest.mark.parametrize(("grow", "varies"), [(True, True), (False, False)])
def test_the_report_says_whether_noise_grows_with_distance(grow, varies):
    # With grow, sigma is 4 mm per metre: 2 mm at 0.5 m against 12 mm at 3 m.
    fit = calibrate(simulated_log(300, seed=4, grow=grow))
    assert fit.noise_varies is varies
    warned = "assume the same noise at every distance" in render_report(fit)
    assert warned is varies, (
        "The scale and offset intervals assume constant noise; say so when it is not."
    )


def test_the_report_says_when_dropout_varies_with_distance():
    rows = [row(1.0, 1.0)] * 100 + [row(3.0, 3.0)] * 60 + [row(3.0, status=Status.NO_ECHO)] * 40
    fit = calibrate(rows)
    assert fit.dropout_varies is True
    assert "dropout differs between distances" in render_report(fit)


# --- Logs ----------------------------------------------------------------------------------------


def test_a_log_round_trips_through_csv(tmp_path):
    rows = simulated_log(20, seed=7) + [row(1.0, status=Status.STUCK)]
    path = tmp_path / "log.csv"
    write_log(rows, path)
    assert read_log(path) == rows


def test_a_log_without_humidity_assumes_fifty_percent(tmp_path):
    path = tmp_path / "log.csv"
    path.write_text(
        "true_distance_m,incidence_deg,temperature_c,width_ns,status\n1.0,0,20,5815,ok\n"
    )
    assert read_log(path)[0].relative_humidity == 50.0


def test_a_log_with_a_byte_order_mark_is_read(tmp_path):
    path = tmp_path / "log.csv"
    write_log([row(1.0, 1.0)], path)
    path.write_bytes(b"\xef\xbb\xbf" + path.read_bytes())
    assert len(read_log(path)) == 1


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("true_distance_m,temperature_c,width_ns,status\n", "incidence_deg"),
        (
            "true_distance_m,incidence_deg,temperature_c,width_ns,status\n1,0,20,,ok\n",
            ":2: an ok row",
        ),
        (
            "true_distance_m,incidence_deg,temperature_c,width_ns,status\nnan,0,20,5815,ok\n",
            ":2: .*finite",
        ),
        ("true_distance_m,incidence_deg,temperature_c,width_ns,status\n1,,20,5815,ok\n", ":2:"),
        ("true_distance_m,incidence_deg,temperature_c,width_ns,status\n1,0,20,58.5,ok\n", ":2:"),
    ],
)
def test_a_malformed_log_is_refused_with_its_file_and_line(tmp_path, text, message):
    path = tmp_path / "log.csv"
    path.write_text(text)
    with pytest.raises(ValueError, match=message):
        read_log(path)


def test_a_log_with_an_unknown_status_is_refused(tmp_path):
    path = tmp_path / "log.csv"
    path.write_text(
        "true_distance_m,incidence_deg,temperature_c,relative_humidity,width_ns,status\n1,0,20,50,,lost\n"
    )
    with pytest.raises(ValueError, match="lost"):
        read_log(path)


@pytest.mark.parametrize("change", [{"median_of": 3}, {"scale": 1.01}, {"offset_m": 0.002}])
def test_logging_refuses_a_driver_that_already_corrects_or_filters(change):
    chip = FakeChip(VirtualClock())
    settings = HcSr04Settings(trigger=TRIGGER, echo=ECHO, **change)
    with HcSr04(chip, chip.clock, settings) as sonar, pytest.raises(ValueError, match="raw"):
        log_pings(sonar, 1.0, 5)


def test_the_logged_rows_carry_the_drivers_air():
    chip = FakeChip(VirtualClock())
    HcSr04Device(chip, TRIGGER, ECHO, Target(np.random.default_rng(1), 1.0, 0.0, 0.0, 0.0))
    settings = HcSr04Settings(
        trigger=TRIGGER, echo=ECHO, temperature_c=25.0, relative_humidity=40.0
    )
    with HcSr04(chip, chip.clock, settings) as sonar:
        (logged,) = log_pings(sonar, 1.0, 1, incidence_deg=5.0)
    assert (logged.temperature_c, logged.relative_humidity, logged.incidence_deg) == (
        25.0,
        40.0,
        5.0,
    )


# --- Report and command line ---------------------------------------------------------------------


def test_the_report_prints_the_driver_settings_that_undo_the_response():
    text = render_report(calibrate([row(d, 2.0 * d + 0.1) for d in (1.0, 1.5, 2.0)]))
    assert "`HcSr04Settings.scale` = 0.50000" in text
    assert "`HcSr04Settings.offset_m` = -0.0500" in text


def test_the_report_shows_the_logged_air_the_scale_is_relative_to():
    rows = [row(1.0, 1.0), row(2.0, 2.0), LogRow(3.0, 0.0, 24.0, 40.0, width_ns(3.0), Status.OK)]
    text = render_report(calibrate(rows))
    assert "20.0 to 24.0 °C" in text and "40 to 50 %" in text


def test_zero_residual_degrees_of_freedom_reads_too_few_not_no_readings():
    text = render_report(calibrate([row(1.0, 1.0), row(2.0, 2.0)]))
    assert "no readings" not in text.split("## Per distance")[0]
    assert "too few readings" in text


def test_the_report_names_the_fields_it_would_fill_and_the_counts_behind_them():
    text = render_report(calibrate(simulated_log(100)))
    for needed in (
        "noise_std",
        "dropout_prob",
        "HcSr04Settings",
        "scale",
        "offset_m",
        "95 %",
        "readings",
    ):
        assert needed in text, f"The report should mention {needed}."


def test_the_command_line_writes_the_report(tmp_path, capsys):
    log, report = tmp_path / "log.csv", tmp_path / "report.md"
    write_log(simulated_log(100), log)
    assert main(["--log", str(log), "--report", str(report)]) == 0
    assert report.read_text().startswith("# HC-SR04 calibration")
    assert str(report) in capsys.readouterr().out


def test_the_command_line_explains_a_log_it_cannot_fit(tmp_path, capsys):
    log = tmp_path / "log.csv"
    write_log(simulated_log(30, distances=(1.0,)), log)
    assert main(["--log", str(log), "--report", str(tmp_path / "r.md")]) == 2
    assert "two or more distances" in capsys.readouterr().err
