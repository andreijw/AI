"""rl_hardware.audio.virtual_microphone.VirtualMicrophone: the timeline, the buffer, clips and noise."""

import numpy as np
import pytest

from rl_hardware.audio.microphone import (
    DEFAULT_FORMAT,
    FRAME_SAMPLES,
    AudioFormat,
    Microphone,
    MicrophoneError,
)
from rl_hardware.audio.pcm import samples
from rl_hardware.audio.virtual_microphone import MotorNoise, VirtualMicrophone
from rl_hardware.fake_gpio import VirtualClock

MS = 1_000_000


def _virtual(clock, **kwargs):
    return VirtualMicrophone(clock, **kwargs)


def _levels(frame):
    return samples(frame).tolist()


def test_a_virtual_read_waits_exactly_its_length_and_stamps_its_first_sample():
    clock = VirtualClock()
    clock.sleep_ns(5 * MS)  # the stream starts when the microphone is made, not at 0
    with _virtual(clock) as mic:
        assert isinstance(mic, Microphone)
        assert mic.format == DEFAULT_FORMAT
        frame = mic.read(FRAME_SAMPLES)
    assert clock.now_ns() == 25 * MS, "320 samples at 16 kHz is exactly 20 ms"
    assert (frame.timestamp_ns, frame.end_ns) == (5 * MS, 25 * MS)
    assert frame.sample_count == FRAME_SAMPLES and len(frame.pcm) == 640
    assert frame.clock_id == clock.clock_id and frame.dropped == 0
    assert _levels(frame) == [0] * FRAME_SAMPLES, "silence without a clip or noise"


def test_virtual_reads_tile_the_timeline_at_44_1_khz():
    clock = VirtualClock()
    mic = _virtual(clock, fmt=AudioFormat(44_100))
    frames = [mic.read(882) for _ in range(50)]
    for before, after in zip(frames, frames[1:], strict=False):
        assert after.timestamp_ns == before.end_ns, "each frame starts where the last ended"
    assert frames[-1].end_ns == clock.now_ns() == 1_000_000_000


def test_a_late_reader_gets_buffered_audio_at_once():
    clock = VirtualClock()
    mic = _virtual(clock)
    clock.sleep_ns(100 * MS)
    frame = mic.read(FRAME_SAMPLES)
    assert clock.now_ns() == 100 * MS, "the audio was already captured: no wait"
    assert (frame.timestamp_ns, frame.dropped) == (0, 0)


def test_a_reader_later_than_the_buffer_loses_the_oldest_audio_and_is_told():
    clock = VirtualClock()
    mic = _virtual(clock, buffer_ns=100 * MS)
    clock.sleep_ns(300 * MS)
    frame = mic.read(FRAME_SAMPLES)
    assert frame.dropped == 3200, "the 200 ms the 100 ms buffer could not hold, in samples"
    assert frame.timestamp_ns == 200 * MS, "the newest 100 ms is kept"
    assert clock.now_ns() == 300 * MS
    assert mic.read(FRAME_SAMPLES).dropped == 0, "reported once"


def test_a_clip_shorter_than_a_read_is_padded_with_silence_and_the_read_is_full():
    clock = VirtualClock()
    mic = _virtual(clock)
    mic.play(np.full(100, 0.5, dtype=np.float32))
    frame = mic.read(FRAME_SAMPLES)
    assert frame.sample_count == FRAME_SAMPLES
    assert _levels(frame) == [16384] * 100 + [0] * 220
    assert _levels(mic.read(FRAME_SAMPLES)) == [0] * FRAME_SAMPLES, "after the clip, silence"


def test_a_clip_plays_at_its_time_on_the_timeline_and_overlapping_clips_mix():
    clock = VirtualClock()
    mic = _virtual(clock)
    mic.play(np.full(200, 0.25, dtype=np.float32), at_ns=5 * MS)  # sample 80 on
    mic.play(np.full(100, 0.25, dtype=np.float32), at_ns=10 * MS)  # sample 160 on
    levels = _levels(mic.read(FRAME_SAMPLES))
    assert levels[:80] == [0] * 80
    assert levels[80:160] == [8192] * 80
    assert levels[160:260] == [16384] * 100, "the two clips sum where they overlap"
    assert levels[260:280] == [8192] * 20
    assert levels[280:] == [0] * 40


def test_a_clip_between_two_sample_times_starts_at_the_next_sample():
    clock = VirtualClock()
    mic = _virtual(clock)
    mic.play(np.full(10, 0.5, dtype=np.float32), at_ns=5 * MS + 1)  # just after sample 80 starts
    levels = _levels(mic.read(FRAME_SAMPLES))
    assert levels[80] == 0 and levels[81:91] == [16384] * 10


def test_a_clip_played_while_the_reader_is_behind_lands_at_the_clocks_time():
    clock = VirtualClock()
    mic = _virtual(clock)
    clock.sleep_ns(10 * MS)
    mic.play(np.full(10, 0.5, dtype=np.float32))  # now: sample 160, ahead of the reader at 0
    levels = _levels(mic.read(FRAME_SAMPLES))
    assert levels[160:170] == [16384] * 10 and levels[:160] == [0] * 160


def test_a_loud_mix_saturates_and_is_counted():
    clock = VirtualClock()
    mic = _virtual(clock)
    mic.play(np.full(10, 0.75, dtype=np.float32))
    mic.play(np.full(10, 0.75, dtype=np.float32))
    levels = _levels(mic.read(FRAME_SAMPLES))
    assert levels[:10] == [32767] * 10
    assert mic.clipped == 10
    mic.play(np.full(5, -1.5, dtype=np.float32))
    mic.read(FRAME_SAMPLES)
    assert mic.clipped == 15, "counted over the stream, not per frame"


def test_the_noise_source_is_asked_for_each_frame_and_added():
    clock = VirtualClock()
    asked = []

    def noise(start_ns, n, fmt):
        asked.append((start_ns, n, fmt, clock.now_ns()))
        return np.full(n, 0.125, dtype=np.float32)

    mic = _virtual(clock, noise=noise)
    mic.play(np.full(10, 0.25, dtype=np.float32))
    levels = _levels(mic.read(FRAME_SAMPLES))
    mic.read(FRAME_SAMPLES)
    assert levels[:10] == [12288] * 10 and levels[10:] == [4096] * 310
    assert asked == [
        (0, FRAME_SAMPLES, DEFAULT_FORMAT, 20 * MS),
        (20 * MS, FRAME_SAMPLES, DEFAULT_FORMAT, 40 * MS),
    ], "asked once the frame is captured, with its first sample's time"


def test_a_closed_virtual_microphone_refuses_to_read():
    mic = _virtual(VirtualClock())
    mic.close()
    with pytest.raises(MicrophoneError, match="closed"):
        mic.read(FRAME_SAMPLES)


@pytest.mark.parametrize(
    "clip",
    [
        np.array([0.0, np.nan], dtype=np.float32),
        np.zeros((2, 10), dtype=np.float32),
    ],
    ids=["nan", "two channels"],
)
def test_a_clip_must_be_one_channel_of_finite_samples(clip):
    with pytest.raises(ValueError):
        _virtual(VirtualClock()).play(clip)


@pytest.mark.parametrize("count", [0, -1, 1.5, True])
def test_a_read_must_ask_for_a_positive_whole_number_of_samples(count):
    with pytest.raises(ValueError):
        _virtual(VirtualClock()).read(count)


@pytest.mark.parametrize("buffer_ns", [0, -1, 0.5])
def test_the_buffer_must_be_a_positive_whole_number_of_ns(buffer_ns):
    with pytest.raises(ValueError):
        _virtual(VirtualClock(), buffer_ns=buffer_ns)


@pytest.mark.parametrize("k", [0, 1, 2, 3, 7, 441])
def test_at_44_1_khz_a_read_drops_exactly_the_samples_past_the_buffer(k):
    # 100 ms holds 4410 samples; a sample time at 44.1 kHz is not a whole number of ns.
    fmt = AudioFormat(44_100)
    capacity = 4410
    clock = VirtualClock()
    mic = _virtual(clock, fmt=fmt, buffer_ns=100 * MS)
    clock.sleep_ns(fmt.ns_at(capacity + k))
    frame = mic.read(882)
    assert frame.dropped == k
    assert frame.timestamp_ns == fmt.ns_at(k), "the newest 4410 samples are kept"


def test_a_played_clip_is_copied_so_changing_the_array_afterwards_changes_nothing():
    clip = np.full(10, 0.5, dtype=np.float32)
    mic = _virtual(VirtualClock())
    mic.play(clip)
    clip[:] = -0.5
    assert _levels(mic.read(FRAME_SAMPLES))[:10] == [16384] * 10


def test_a_clip_whose_start_was_already_read_is_heard_from_the_read_position_on():
    clock = VirtualClock()
    mic = _virtual(clock)
    mic.read(FRAME_SAMPLES)  # samples 0 to 319 are read
    mic.play(np.full(100, 0.5, dtype=np.float32), at_ns=15 * MS)  # sample 240 on
    levels = _levels(mic.read(FRAME_SAMPLES))
    assert levels[:20] == [16384] * 20, "samples 320 to 339: the clip's last 20"
    assert levels[20:] == [0] * 300


def test_a_nan_from_the_noise_source_makes_the_read_raise():
    def noise(start_ns, n, fmt):
        return np.full(n, np.nan, dtype=np.float32)

    with pytest.raises(ValueError, match="finite"):
        _virtual(VirtualClock(), noise=noise).read(FRAME_SAMPLES)


def test_a_frame_read_late_gets_the_motor_noise_of_the_speeds_when_it_is_read():
    # The documented approximation: the speeds are sampled at the read, not at the capture.
    clock = VirtualClock()
    speeds = [0.0, 0.0]
    mic = _virtual(clock, noise=MotorNoise(lambda: speeds, np.random.default_rng(0)))
    assert set(_levels(mic.read(FRAME_SAMPLES))) == {0}, "at rest"
    clock.sleep_ns(100 * MS)  # the wheels were still while this audio was captured
    speeds[:] = [0.4, 0.4]
    late = mic.read(FRAME_SAMPLES)
    assert late.end_ns == 40 * MS < clock.now_ns()
    assert any(_levels(late)), "noisy: the speeds of the read's time"
