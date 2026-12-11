"""rl_hardware.audio.microphone: the audio format, a frame, and the microphone interface."""

import pytest

from rl_hardware.audio.microphone import (
    DEFAULT_FORMAT,
    FRAME_SAMPLES,
    SAMPLE_WIDTH,
    AudioFormat,
    AudioFrame,
    Microphone,
)
from rl_hardware.fake_gpio import VirtualClock
from tests.voice_doubles import ClockMicrophone


def test_the_default_format_is_16_khz_mono_and_a_frame_is_20_ms():
    assert AudioFormat(16_000, 1) == DEFAULT_FORMAT
    assert SAMPLE_WIDTH == 2, "16-bit samples"
    assert DEFAULT_FORMAT.ns_at(FRAME_SAMPLES) == 20_000_000, "320 samples at 16 kHz is 20 ms"
    assert DEFAULT_FORMAT.bytes_for(FRAME_SAMPLES) == 640


@pytest.mark.parametrize(
    "rate, channels", [(0, 1), (-16_000, 1), (16_000.0, 1), (True, 1), (16_000, 2), (16_000, 0)]
)
def test_a_format_refuses_a_bad_rate_or_more_than_one_channel(rate, channels):
    with pytest.raises(ValueError):
        AudioFormat(rate, channels)


@pytest.mark.parametrize("rate", [16_000, 44_100, 48_000])
def test_sample_times_are_exact_and_never_drift(rate):
    fmt = AudioFormat(rate)
    # A million samples, summed frame by frame as a stream would: the integer form does not drift.
    assert fmt.ns_at(rate) == 1_000_000_000, "one second of samples is exactly one second"
    assert fmt.ns_at(1_000_000) == 1_000_000 * 1_000_000_000 // rate
    assert fmt.ns_at(0) == 0
    # Floating-point division rounds some of these (at 48 kHz from sample 99) a nanosecond off.
    wrong = [i for i in range(rate) if fmt.ns_at(i) != i * 1_000_000_000 // rate]
    assert not wrong, f"sample times off the exact integer floor at samples {wrong[:5]}"


def test_a_44_1_khz_sample_is_not_a_whole_number_of_ns_but_its_frames_tile():
    fmt = AudioFormat(44_100)
    ends = [fmt.ns_at(882 * k) for k in range(1, 51)]
    assert ends[-1] == 1_000_000_000, "fifty 20 ms frames end at exactly 1 s"
    assert fmt.ns_at(1) == 22_675, "one sample is 22 675.7 ns, floored"


def test_reads_tile_one_frame_after_another_on_the_clock():
    clock = VirtualClock()
    with ClockMicrophone(clock) as mic:
        assert isinstance(mic, Microphone), "the test double implements the interface"
        first, second = mic.read(FRAME_SAMPLES), mic.read(FRAME_SAMPLES)
    assert isinstance(first, AudioFrame)
    assert (first.timestamp_ns, first.end_ns) == (0, 20_000_000)
    assert (second.timestamp_ns, second.end_ns) == (20_000_000, 40_000_000), "frames tile"
    assert len(second.pcm) == 640 and second.sample_count == FRAME_SAMPLES
    assert second.clock_id == clock.clock_id and second.dropped == 0
    assert clock.now_ns() == 40_000_000, "a read waits until its last sample is captured"
