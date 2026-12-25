"""rl_hardware.audio.clips: clips from samples, from WAV files and from tones."""

import numpy as np
import pytest

from rl_hardware.audio.clips import clip_from_samples, load_clip, tone_clip
from rl_hardware.audio.microphone import DEFAULT_FORMAT, AudioFormat
from rl_hardware.audio.pcm import samples, tone
from rl_hardware.audio.wav import write_wav
from tests.runtime_helpers import MS

RATE = DEFAULT_FORMAT.sample_rate


def test_a_clip_from_samples_holds_them_as_16_bit_pcm():
    clip = clip_from_samples([0.0, 0.5, -0.5], 8_000)
    assert clip.format == AudioFormat(8_000)
    np.testing.assert_array_equal(samples(clip.pcm), [0, 16384, -16384])


def test_samples_out_of_full_scale_saturate():
    np.testing.assert_array_equal(
        samples(clip_from_samples([2.0, -2.0], RATE).pcm), [32767, -32768]
    )


def test_a_signal_of_two_channels_is_refused():
    with pytest.raises(ValueError, match="one channel"):
        clip_from_samples(np.zeros((2, 2)), RATE)


def test_load_clip_resamples_to_the_speakers_rate(tmp_path):
    path = tmp_path / "beep.wav"
    write_wav(path, tone(440.0, 0.1, 48_000), 48_000)
    clip = load_clip(path, DEFAULT_FORMAT)
    assert clip.format == DEFAULT_FORMAT
    assert len(clip.pcm) == 2 * 1600, "0.1 s at 16 kHz"
    assert clip.duration_ns == 100 * MS


def test_load_clip_keeps_a_file_at_the_speakers_rate_as_it_is(tmp_path):
    path = tmp_path / "beep.wav"
    write_wav(path, [0.0, 0.25, -0.25], RATE)
    np.testing.assert_array_equal(samples(load_clip(path, DEFAULT_FORMAT).pcm), [0, 8192, -8192])


def test_a_tone_clip_joins_its_notes_and_rests():
    clip = tone_clip(DEFAULT_FORMAT, (440.0, 0.1), (0.0, 0.05), (880.0, 0.1), amplitude=0.5)
    pcm = samples(clip.pcm)
    assert pcm.size == 1600 + 800 + 1600
    assert np.all(pcm[1600:2400] == 0), "the rest is silence"
    assert np.abs(pcm[:1600]).max() == pytest.approx(16384, abs=50)
    assert np.abs(pcm[2400:]).max() == pytest.approx(16384, abs=50)


def test_each_note_fades_in_and_out_so_it_does_not_click():
    # A 4 kHz sine at 16 kHz is 0, a, 0, -a: full amplitude on every odd sample.
    pcm = samples(tone_clip(DEFAULT_FORMAT, (4000.0, 0.1), amplitude=0.5).pcm).astype(int)
    fade = RATE * 5 // 1000  # 5 ms: 80 samples
    assert abs(pcm[1]) < 500, "the start is faded in"
    assert abs(pcm[-1]) < 500, "the end is faded out"
    assert abs(pcm[fade + 1]) == pytest.approx(16384, abs=2), "full after the fade"


def test_the_default_amplitude_is_quiet_of_full_scale():
    pcm = samples(tone_clip(DEFAULT_FORMAT, (4000.0, 0.1)).pcm).astype(int)
    assert np.abs(pcm).max() == pytest.approx(0.3 * 32768, abs=2)


@pytest.mark.parametrize(
    ("notes", "message"),
    [((), "note"), (((-1.0, 0.1),), "frequency"), (((0.0, -0.1),), "length")],
)
def test_a_tone_clip_refuses_what_it_cannot_play(notes, message):
    with pytest.raises(ValueError, match=message):
        tone_clip(DEFAULT_FORMAT, *notes)
