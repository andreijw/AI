"""rl_hardware.audio.wav: 16-bit WAV files to and from float samples, and playing one into a
microphone."""

import wave

import numpy as np
import pytest

from rl_hardware.audio.microphone import DEFAULT_FORMAT, AudioFormat
from rl_hardware.audio.pcm import samples, to_float, to_pcm, tone
from rl_hardware.audio.virtual_microphone import VirtualMicrophone
from rl_hardware.audio.wav import Playable, play_wav, read_wav, write_wav
from rl_hardware.fake_gpio import VirtualClock

MS = 1_000_000
STEP = 1 / 32768


def _write_raw(path, frames: bytes, *, rate=16_000, channels=1, width=2):
    with wave.open(str(path), "wb") as out:
        out.setnchannels(channels)
        out.setsampwidth(width)
        out.setframerate(rate)
        out.writeframes(frames)


def test_a_tone_round_trips_through_a_file_within_half_a_step(tmp_path):
    clip = tone(440.0, 0.25, 22_050, amplitude=0.7)
    path = tmp_path / "tone.wav"
    assert write_wav(path, clip, 22_050) == 0, "nothing clipped"
    back, rate = read_wav(path)
    assert rate == 22_050
    assert back.dtype == np.float32 and back.shape == clip.shape
    np.testing.assert_allclose(back, clip, atol=0.5 * STEP + 1e-7)


def test_the_file_written_is_16_bit_mono_pcm_at_the_rate(tmp_path):
    path = tmp_path / "x.wav"
    write_wav(path, np.array([0.5, -0.5, 0.0], dtype=np.float32), 8_000)
    with wave.open(str(path), "rb") as wav:
        assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (1, 2, 8_000)
        assert samples(wav.readframes(3)).tolist() == [16384, -16384, 0]


def test_writing_counts_the_clipped_samples_as_to_pcm_does(tmp_path):
    loud = np.array([2.0, 0.5, -1.5, 1.0], dtype=np.float32)
    assert write_wav(tmp_path / "loud.wav", loud, 16_000) == to_pcm(loud)[1] == 3


def test_several_channels_are_averaged_to_one(tmp_path):
    left, right = to_pcm([0.5, 0.25, -1.0])[0], to_pcm([0.0, 0.25, -0.5])[0]
    interleaved = b"".join(left[i : i + 2] + right[i : i + 2] for i in range(0, len(left), 2))
    path = tmp_path / "stereo.wav"
    _write_raw(path, interleaved, channels=2, rate=44_100)
    mono, rate = read_wav(path)
    assert rate == 44_100
    np.testing.assert_allclose(mono, [0.25, 0.25, -0.75], atol=1e-7)


@pytest.mark.parametrize("width, bits", [(1, 8), (3, 24), (4, 32)])
def test_a_sample_width_other_than_16_bits_is_refused_naming_it_and_a_conversion(
    tmp_path, width, bits
):
    path = tmp_path / f"w{bits}.wav"
    _write_raw(path, bytes(width * 4), width=width)
    with pytest.raises(ValueError, match=rf"{bits}-bit.*sox"):
        read_wav(path)


def test_a_file_that_is_not_a_wav_is_refused_naming_it(tmp_path):
    path = tmp_path / "notes.wav"
    path.write_bytes(b"this is not RIFF data at all")
    with pytest.raises(ValueError, match="notes.wav"):
        read_wav(path)


def test_an_empty_file_reads_as_no_samples(tmp_path):
    path = tmp_path / "empty.wav"
    write_wav(path, np.zeros(0, dtype=np.float32), 16_000)
    clip, rate = read_wav(path)
    assert rate == 16_000 and clip.dtype == np.float32 and clip.size == 0


@pytest.mark.parametrize("rate", [0, -16_000, 16_000.0, True])
def test_writing_refuses_a_rate_that_is_not_a_positive_whole_number(tmp_path, rate):
    with pytest.raises(ValueError, match="rate"):
        write_wav(tmp_path / "x.wav", np.zeros(4, dtype=np.float32), rate)


def test_writing_refuses_more_than_one_channel(tmp_path):
    with pytest.raises(ValueError, match="one channel"):
        write_wav(tmp_path / "x.wav", np.zeros((4, 2), dtype=np.float32), 16_000)


def test_the_virtual_microphone_is_playable():
    assert isinstance(VirtualMicrophone(VirtualClock()), Playable)


def test_a_44_1_khz_clip_is_played_at_16_khz_at_its_time(tmp_path):
    clip = tone(1000.0, 0.2, 44_100, amplitude=0.5)
    path = tmp_path / "clip.wav"
    write_wav(path, clip, 44_100)
    clock = VirtualClock()
    mic = VirtualMicrophone(clock)
    played = play_wav(mic, path, at_ns=100 * MS)
    assert played.dtype == np.float32
    assert played.size == 3200, "0.2 s at 16 kHz"
    heard = np.concatenate([to_float(samples(mic.read(320))) for _ in range(20)])  # 0.4 s
    assert np.all(heard[:1600] == 0), "silence until the clip's time, 100 ms"
    np.testing.assert_allclose(heard[1600:4800], played, atol=0.5 * STEP + 1e-7)
    assert np.all(heard[4800:] == 0), "silence after its 200 ms"
    spectrum = np.abs(np.fft.rfft(heard[1600:4800]))
    assert np.argmax(spectrum) * DEFAULT_FORMAT.sample_rate / 3200 == pytest.approx(1000.0)


def test_a_clip_at_the_microphone_rate_is_played_unchanged_now_by_default(tmp_path):
    clock = VirtualClock(start_ns=40 * MS)
    mic = VirtualMicrophone(clock, AudioFormat(8_000))
    clip = tone(500.0, 0.01, 8_000)
    path = tmp_path / "same.wav"
    write_wav(path, clip, 8_000)
    played = play_wav(mic, path)
    np.testing.assert_allclose(played, clip, atol=0.5 * STEP + 1e-7)
    np.testing.assert_allclose(to_float(samples(mic.read(80))), played, atol=0.5 * STEP + 1e-7)
