"""rl_hardware.audio.resample: whole clips from one sample rate to another, without aliasing."""

import math

import numpy as np
import pytest

from rl_hardware.audio.pcm import tone
from rl_hardware.audio.resample import resample

RATES = [(48_000, 16_000), (44_100, 16_000), (8_000, 16_000), (22_050, 16_000)]


def _peak(signal, rate):
    """The frequency and amplitude of ``signal``'s strongest component (Hann window, so a tone
    between bins is still measured within a fraction of a dB)."""
    window = np.hanning(signal.size)
    spectrum = np.abs(np.fft.rfft(signal * window))
    k = int(np.argmax(spectrum))
    # Parabolic interpolation of the log magnitude around the peak.
    a, b, c = np.log(spectrum[k - 1 : k + 2])
    shift = 0.5 * (a - c) / (a - 2 * b + c)
    amplitude = math.exp(b - 0.25 * (a - c) * shift) * 2 / window.sum()
    return (k + shift) * rate / signal.size, amplitude


def _middle(signal, fraction=0.2):
    """``signal`` without its first and last ``fraction``: away from the zero-padded edges."""
    cut = int(signal.size * fraction)
    return signal[cut : signal.size - cut]


def test_equal_rates_return_an_equal_copy():
    signal = tone(440.0, 0.1, 16_000)
    out = resample(signal, 16_000, 16_000)
    assert out.dtype == np.float32
    np.testing.assert_array_equal(out, signal)
    out[0] = 9.0
    assert signal[0] != 9.0, "a copy, not the caller's array"


@pytest.mark.parametrize("from_rate, to_rate", RATES)
@pytest.mark.parametrize("n", [0, 1, 999, 4_410])
def test_the_output_holds_ceil_n_times_the_rate_ratio_samples(from_rate, to_rate, n):
    out = resample(np.zeros(n, dtype=np.float32), from_rate, to_rate)
    assert out.dtype == np.float32
    assert out.size == math.ceil(n * to_rate / from_rate)


@pytest.mark.parametrize("from_rate", [48_000, 44_100])
def test_a_1_khz_tone_keeps_its_frequency_and_amplitude(from_rate):
    out = resample(tone(1000.0, 1.0, from_rate, amplitude=0.5), from_rate, 16_000)
    frequency, amplitude = _peak(_middle(out), 16_000)
    assert frequency == pytest.approx(1000.0, abs=0.5)
    assert 20 * math.log10(amplitude / 0.5) == pytest.approx(0.0, abs=0.1), "within 0.1 dB"


def test_a_tone_upsampled_keeps_its_frequency_and_amplitude():
    out = resample(tone(1000.0, 1.0, 8_000, amplitude=0.5), 8_000, 16_000)
    frequency, amplitude = _peak(_middle(out), 16_000)
    assert frequency == pytest.approx(1000.0, abs=0.5)
    assert 20 * math.log10(amplitude / 0.5) == pytest.approx(0.0, abs=0.1)


@pytest.mark.parametrize("frequency", [8_800.0, 10_000.0, 12_000.0, 20_000.0])
def test_a_tone_above_the_new_nyquist_is_suppressed_not_folded(frequency):
    """From 48 kHz to 16 kHz, a 10 kHz tone would fold to 6 kHz: the filter removes it first (a
    linear interpolation keeps it at about -13 dB)."""
    out = resample(tone(frequency, 1.0, 48_000, amplitude=0.5), 48_000, 16_000)
    rms = float(np.sqrt(np.mean(_middle(out).astype(np.float64) ** 2)))
    assert 20 * math.log10(rms / (0.5 / math.sqrt(2))) < -60.0


def test_dc_passes_with_a_gain_of_one_away_from_the_edges():
    for from_rate, to_rate in RATES:
        out = resample(np.full(4_000, 0.25, dtype=np.float32), from_rate, to_rate)
        np.testing.assert_allclose(_middle(out, 0.25), 0.25, rtol=1e-5)


@pytest.mark.parametrize("bad", [0, -16_000, 16_000.5, 16_000.0, True, None])
def test_a_rate_that_is_not_a_positive_whole_number_is_refused(bad):
    signal = np.zeros(8, dtype=np.float32)
    with pytest.raises(ValueError, match="rate"):
        resample(signal, bad, 16_000)
    with pytest.raises(ValueError, match="rate"):
        resample(signal, 16_000, bad)


@pytest.mark.parametrize("bad", [math.nan, math.inf])
def test_a_signal_that_is_not_finite_is_refused(bad):
    with pytest.raises(ValueError, match="finite"):
        resample(np.array([0.0, bad, 0.0]), 48_000, 16_000)


def test_a_signal_of_more_than_one_channel_is_refused():
    with pytest.raises(ValueError, match="one channel"):
        resample(np.zeros((8, 2)), 48_000, 16_000)


@pytest.mark.parametrize("from_rate, to_rate", RATES)
def test_output_sample_j_is_the_signal_at_time_j_over_the_new_rate(from_rate, to_rate):
    """A ramp passes a symmetric low-pass filter unchanged, so each output sample must be the ramp
    at its own time: a filter off by one input sample would be off by a whole step."""
    n = 4_000
    out = resample(np.arange(n, dtype=np.float64) / n, from_rate, to_rate)
    j = np.arange(out.size)
    expected = j * from_rate / to_rate / n
    middle = slice(out.size // 4, 3 * out.size // 4)
    np.testing.assert_allclose(out[middle], expected[middle], atol=0.05 / n)
