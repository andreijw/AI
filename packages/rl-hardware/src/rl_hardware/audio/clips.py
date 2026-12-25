"""Clips for a speaker (:class:`~rl_hardware.audio.speaker.Clip`): from float samples, from a WAV
file at the speaker's rate, and from tones.

Make clips before the run: :func:`load_clip` reads and resamples a file, which is too slow to do
inside a tick. NumPy.
"""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from rl_hardware.audio.microphone import AudioFormat
from rl_hardware.audio.pcm import one_channel, to_pcm, tone
from rl_hardware.audio.resample import resample
from rl_hardware.audio.speaker import Clip
from rl_hardware.audio.wav import WavPath, read_wav
from rl_hardware.values import check_non_negative

#: How long each note of a tone clip takes to fade in and out, so that it does not click.
FADE_S = 0.005


def clip_from_samples(signal: ArrayLike, rate: int) -> Clip:
    """``signal``, one channel of float samples in ``[-1, 1)`` at ``rate``, as a clip.

    Samples outside full scale saturate, and are not counted or reported (a resampled loud file may
    overshoot by a little).

    Raises:
        ValueError: ``rate`` is not a positive whole number, or ``signal`` is not one channel of
            finite samples.
    """
    pcm, _ = to_pcm(one_channel(signal, "A clip's signal"))
    return Clip(pcm, AudioFormat(rate))


def load_clip(path: WavPath, fmt: AudioFormat) -> Clip:
    """The 16-bit PCM WAV file at ``path`` as a clip in ``fmt`` (a speaker's ``format``), resampled
    to its rate, several channels averaged to one.

    Raises:
        ValueError: The file is not a 16-bit PCM WAV file.
        OSError: The file cannot be read.
    """
    signal, rate = read_wav(path)
    return clip_from_samples(resample(signal, rate, fmt.sample_rate), fmt.sample_rate)


def tone_clip(fmt: AudioFormat, *notes: tuple[float, float], amplitude: float = 0.3) -> Clip:
    """Tones one after another in ``fmt``, each ``(frequency in Hz, seconds)``; 0 Hz is a rest.

    Raises:
        ValueError: No note, or a note or amplitude :func:`~rl_hardware.audio.pcm.tone` refuses.
    """
    if not notes:
        raise ValueError("A tone clip needs at least one note, (frequency, seconds).")
    parts = [_note(fmt.sample_rate, hz, seconds, amplitude) for hz, seconds in notes]
    return clip_from_samples(np.concatenate(parts), fmt.sample_rate)


def _note(rate: int, frequency: float, seconds: float, amplitude: float) -> NDArray[np.float32]:
    """One note, faded in and out; silence for a rest."""
    if frequency == 0:
        check_non_negative("A rest's", "length in seconds", seconds)
        return np.zeros(round(seconds * rate), dtype=np.float32)
    signal = tone(frequency, seconds, rate, amplitude)
    fade = min(round(FADE_S * rate), signal.size // 2)
    ramp = np.linspace(0.0, 1.0, fade, endpoint=False, dtype=np.float32)
    signal[:fade] *= ramp
    signal[signal.size - fade :] *= ramp[::-1]
    return signal
