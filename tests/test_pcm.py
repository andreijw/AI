"""rl_hardware.audio.pcm: 16-bit PCM to and from float samples, and the test signals."""

import numpy as np
import pytest

from rl_hardware.audio.microphone import AudioFrame
from rl_hardware.audio.pcm import mix, one_channel, samples, to_float, to_pcm, tone, white_noise


def test_float_samples_round_trip_through_pcm_within_half_a_step():
    signal = np.linspace(-1.0, 0.999, 1001, dtype=np.float32)
    pcm, clipped = to_pcm(signal)
    assert clipped == 0
    assert len(pcm) == 2 * signal.size, "two bytes a sample"
    back = to_float(samples(pcm))
    assert back.dtype == np.float32
    np.testing.assert_allclose(back, signal, atol=0.5 / 32768 + 1e-7)


def test_the_bytes_are_signed_16_bit_little_endian():
    pcm, _ = to_pcm(np.array([0.5, -1.0, 0.0], dtype=np.float32))
    assert pcm == (16384).to_bytes(2, "little", signed=True) + (-32768).to_bytes(
        2, "little", signed=True
    ) + bytes(2)


def test_samples_reads_a_frame_or_bytes_without_copying():
    pcm, _ = to_pcm(np.array([0.25, -0.25], dtype=np.float32))
    frame = AudioFrame(pcm, 2, 0, 125_000, "virtual")
    view = samples(frame)
    assert view.dtype == np.dtype("<i2")
    assert view.tolist() == [8192, -8192]
    assert samples(pcm).tolist() == [8192, -8192]
    assert not view.flags.writeable, "a view of the frame's bytes, not a copy"


def test_a_loud_signal_saturates_like_an_adc_and_the_clipped_samples_are_counted():
    pcm, clipped = to_pcm(np.array([2.0, 1.0, 0.5, -1.0, -3.0], dtype=np.float32))
    assert samples(pcm).tolist() == [32767, 32767, 16384, -32768, -32768]
    assert clipped == 3, "+2, +1 (full scale is [-1, 1)) and -3; -1 is representable"


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_pcm_conversion_refuses_nan_or_inf(bad):
    with pytest.raises(ValueError, match="finite"):
        to_pcm(np.array([0.0, bad], dtype=np.float32))


def test_mix_sums_and_pads_the_shorter_signal():
    mixed = mix(np.ones(4, dtype=np.float32), np.full(2, 0.5, dtype=np.float32))
    assert mixed.dtype == np.float32
    assert mixed.tolist() == [1.5, 1.5, 1.0, 1.0]
    assert mix().size == 0


def test_a_tone_has_its_frequency_length_and_amplitude():
    rate = 16_000
    signal = tone(440.0, 0.5, rate, amplitude=0.25)
    assert signal.dtype == np.float32 and signal.size == 8000
    assert np.max(np.abs(signal)) == pytest.approx(0.25, rel=1e-3)
    spectrum = np.abs(np.fft.rfft(signal))
    assert np.argmax(spectrum) * rate / signal.size == pytest.approx(440.0, abs=2.0)


def test_white_noise_has_its_rms_and_is_reproducible_from_its_generator():
    first = white_noise(1.0, 16_000, 0.1, np.random.default_rng(5))
    again = white_noise(1.0, 16_000, 0.1, np.random.default_rng(5))
    assert first.dtype == np.float32 and first.size == 16_000
    assert np.sqrt(np.mean(first.astype(np.float64) ** 2)) == pytest.approx(0.1, rel=0.03)
    np.testing.assert_array_equal(first, again)


@pytest.mark.parametrize(
    "call",
    [
        lambda: tone(440.0, -1.0, 16_000),
        lambda: tone(440.0, 1.0, 0),
        lambda: white_noise(1.0, 16_000, -0.1, np.random.default_rng(0)),
    ],
    ids=["negative length", "zero rate", "negative rms"],
)
def test_the_signals_refuse_impossible_values(call):
    with pytest.raises(ValueError):
        call()


def test_a_sample_inside_full_scale_is_not_counted_as_clipped():
    just_below_one = np.nextafter(np.float32(1.0), np.float32(0.0))
    pcm, clipped = to_pcm(np.array([just_below_one, -1.0], dtype=np.float32))
    assert samples(pcm).tolist() == [32767, -32768]
    assert clipped == 0, "inside [-1, 1): rounded to the top step, not clipped"
    # At amplitude 1.0 the float32 peaks that round to exactly +1.0 are past the top step: they clip.
    signal = tone(440.0, 1.0, 16_000, amplitude=1.0)
    assert to_pcm(signal)[1] == np.count_nonzero(signal >= 1.0) > 0
    # Just under it, the peaks round up to 32768 and are brought back to 32767 uncounted.
    signal = tone(440.0, 1.0, 16_000, amplitude=32767.75 / 32768)
    pcm, clipped = to_pcm(signal)
    assert samples(pcm).max() == 32767 and clipped == 0


@pytest.mark.parametrize("frequency", [8000.0, 9000.0])
def test_a_tone_at_or_above_half_the_rate_is_refused(frequency):
    with pytest.raises(ValueError, match="half"):
        tone(frequency, 1.0, 16_000)


@pytest.mark.parametrize("amplitude", [np.nan, np.inf, True])
def test_a_tone_refuses_an_amplitude_that_is_not_a_finite_number(amplitude):
    with pytest.raises(ValueError, match="amplitude"):
        tone(440.0, 1.0, 16_000, amplitude=amplitude)


def test_one_channel_returns_a_float64_copy_and_names_what_it_refuses():
    clip = np.array([0.5, -0.25], dtype=np.float32)
    checked = one_channel(clip, "A clip")
    assert checked.dtype == np.float64 and checked.tolist() == [0.5, -0.25]
    checked[0] = 9.0
    assert clip[0] == 0.5, "a copy"
    with pytest.raises(ValueError, match=r"^A clip must be one channel"):
        one_channel(np.zeros((2, 3)), "A clip")
    with pytest.raises(ValueError, match=r"^A clip's samples must be finite"):
        one_channel([0.0, np.inf], "A clip")
