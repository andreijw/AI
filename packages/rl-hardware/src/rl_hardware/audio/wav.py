"""16-bit WAV files to and from float samples, and playing one into a microphone.

:func:`read_wav` returns a file's samples as ``float32`` in full scale ``[-1, 1)`` with its sample
rate; it reads 16-bit PCM only (another width is refused with a ``sox`` command that converts it)
and averages several channels to one. :func:`write_wav` writes one channel as 16-bit PCM, saturating
as :func:`~rl_hardware.audio.pcm.to_pcm` does. :func:`play_wav` reads a file, resamples it to a
microphone's rate (:func:`~rl_hardware.audio.resample.resample`) and plays it at a time: recorded
clips spoken to the virtual robot, or to a recogniser, through a
:class:`~rl_hardware.audio.virtual_microphone.VirtualMicrophone`.

Recording a clip on the robot: ``arecord -D plughw:C,D -f S16_LE -r 16000 -c 1 -d 3 clip.wav``.

NumPy and the standard library's :mod:`wave`.
"""

import os
import wave
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from rl_hardware.audio.microphone import SAMPLE_WIDTH, AudioFormat
from rl_hardware.audio.pcm import one_channel, samples, to_float, to_pcm
from rl_hardware.audio.resample import resample
from rl_hardware.values import check_positive_int

#: What a WAV path may be.
WavPath = str | os.PathLike[str]


@runtime_checkable
class Playable(Protocol):
    """A microphone a clip can be played into:
    :class:`~rl_hardware.audio.virtual_microphone.VirtualMicrophone` is one."""

    @property
    def format(self) -> AudioFormat:
        """The stream's format."""
        ...

    def play(self, clip: ArrayLike, at_ns: int | None = None) -> None:
        """Place ``clip``, float samples at the stream's rate, on the timeline from ``at_ns``
        (default: now)."""
        ...


def read_wav(path: WavPath) -> tuple[NDArray[np.float32], int]:
    """A 16-bit PCM WAV file's samples, one channel, and its sample rate.

    Returns:
        ``float32`` samples in ``[-1, 1)`` (several channels averaged to one; an empty file gives
        none), and the rate in samples per second.

    Raises:
        ValueError: The file is not a PCM WAV file, or its samples are not 16-bit.
        OSError: The file cannot be read.
    """
    try:
        with wave.open(os.fspath(path), "rb") as wav:
            width, channels, rate = wav.getsampwidth(), wav.getnchannels(), wav.getframerate()
            data = wav.readframes(wav.getnframes())
    except (wave.Error, EOFError) as error:
        raise ValueError(f"{os.fspath(path)} is not a PCM WAV file: {error}") from error
    if width != SAMPLE_WIDTH:
        raise ValueError(
            f"{os.fspath(path)} has {8 * width}-bit samples; only 16-bit PCM is read. "
            f"Convert it with: sox {os.fspath(path)} -b 16 converted.wav"
        )
    pcm = to_float(samples(data))
    if channels > 1:
        pcm = pcm.reshape(-1, channels).mean(axis=1, dtype=np.float32)
    return pcm, rate


def write_wav(path: WavPath, signal: ArrayLike, rate: int) -> int:
    """Write ``signal``, one channel of float samples in ``[-1, 1)``, as a 16-bit PCM WAV file.

    Returns:
        How many samples were outside full scale and saturated.

    Raises:
        ValueError: ``rate`` is not a positive whole number, or ``signal`` is not one channel of
            finite samples.
    """
    check_positive_int("A WAV file's", "rate", rate)
    pcm, clipped = to_pcm(one_channel(signal, "A WAV file's signal"))
    with wave.open(os.fspath(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(SAMPLE_WIDTH)
        wav.setframerate(rate)
        wav.writeframes(pcm)
    return clipped


def play_wav(mic: Playable, path: WavPath, at_ns: int | None = None) -> NDArray[np.float32]:
    """Play the WAV file at ``path`` into ``mic`` from ``at_ns`` (default: now), resampled to the
    microphone's rate.

    Returns:
        The samples played, at the microphone's rate.

    Raises:
        ValueError: The file is not a 16-bit PCM WAV file.
        OSError: The file cannot be read.
    """
    clip, rate = read_wav(path)
    played = resample(clip, rate, mic.format.sample_rate)
    mic.play(played, at_ns)
    return played
