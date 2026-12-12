"""16-bit PCM to and from float samples, and the test signals the virtual microphone plays.

Float samples are ``float32`` with full scale ``[-1, 1)``: ``-1.0`` is the most negative 16-bit
sample and ``+1.0`` is one step past the most positive. :func:`to_pcm` saturates out-of-range samples
as an ADC does and counts them, and refuses NaN and infinity, which have no level. Every random draw
takes the caller's ``np.random.Generator``.

NumPy; the microphone interface itself (:mod:`~rl_hardware.audio.microphone`) is standard library.
"""

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

from rl_hardware.audio.microphone import AudioFrame
from rl_hardware.values import check_non_negative, check_positive, check_positive_int, is_number

#: The PCM dtype: signed 16-bit little-endian.
PCM_DTYPE = np.dtype("<i2")
_FULL_SCALE = 32768.0


def samples(pcm: AudioFrame | bytes) -> NDArray[np.int16]:
    """A frame's (or raw PCM bytes') samples as a read-only ``int16`` view, without a copy."""
    data = pcm.pcm if isinstance(pcm, AudioFrame) else pcm
    return np.frombuffer(data, dtype=PCM_DTYPE)


def one_channel(signal: ArrayLike, what: str) -> NDArray[np.float64]:
    """``signal`` as a ``float64`` array (a copy), checked to be one channel of finite samples.

    Raises:
        ValueError: ``signal`` is not one-dimensional, or holds NaN or infinity; the message
            starts with ``what`` ("A clip").
    """
    array = np.array(signal, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"{what} must be one channel of samples, got shape {array.shape}.")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{what}'s samples must be finite.")
    return array


def to_float(pcm: NDArray[np.int16]) -> NDArray[np.float32]:
    """16-bit samples as ``float32`` in ``[-1, 1)``."""
    return (np.asarray(pcm, dtype=np.float32) / np.float32(_FULL_SCALE)).astype(np.float32)


def to_pcm(signal: ArrayLike) -> tuple[bytes, int]:
    """Float samples (full scale ``[-1, 1)``) as 16-bit PCM bytes, rounded to the nearest step.

    Returns:
        The bytes, and how many samples were outside full scale and saturated.

    Raises:
        ValueError: A sample is NaN or infinite.
    """
    scaled = np.asarray(signal, dtype=np.float64) * _FULL_SCALE
    if not np.all(np.isfinite(scaled)):
        raise ValueError("PCM samples must be finite: a NaN or an infinity has no level.")
    # Clipped: outside full scale [-1, 1). A sample just below 1 rounds up past the top step and is
    # brought back to it, which is rounding, not clipping.
    clipped = int(np.count_nonzero((scaled < -_FULL_SCALE) | (scaled >= _FULL_SCALE)))
    low, high = np.iinfo(np.int16).min, np.iinfo(np.int16).max
    return np.clip(np.rint(scaled), low, high).astype(PCM_DTYPE).tobytes(), clipped


def _sample_count(seconds: float, rate: int) -> int:
    check_non_negative("A signal's", "length in seconds", seconds)
    check_positive_int("A signal's", "rate", rate)
    return round(seconds * rate)


def tone(
    frequency: float, seconds: float, rate: int, amplitude: float = 0.5
) -> NDArray[np.float32]:
    """A sine of ``frequency`` Hz and peak ``amplitude``, ``seconds`` long at ``rate`` samples/s.

    Raises:
        ValueError: A length or rate out of range, a frequency that is not positive or not below
            half the rate (it would alias), or an amplitude that is not a finite number.
    """
    check_positive("A tone's", "frequency", frequency)
    n = _sample_count(seconds, rate)
    if frequency >= rate / 2:
        raise ValueError(
            f"A tone's frequency must be below half the rate, {rate / 2:g} Hz, got {frequency!r}."
        )
    if not (is_number(amplitude) and math.isfinite(amplitude)):
        raise ValueError(f"A tone's amplitude must be a finite number, got {amplitude!r}.")
    phase = 2 * np.pi * frequency * np.arange(n) / rate
    return (amplitude * np.sin(phase)).astype(np.float32)


def white_noise(
    seconds: float, rate: int, rms: float, rng: np.random.Generator
) -> NDArray[np.float32]:
    """Gaussian white noise of the given ``rms``, ``seconds`` long at ``rate`` samples/s.

    Raises:
        ValueError: A length or rate out of range, or a negative ``rms``.
    """
    check_non_negative("Noise's", "rms", rms)
    return (rms * rng.standard_normal(_sample_count(seconds, rate))).astype(np.float32)


def mix(*signals: ArrayLike) -> NDArray[np.float32]:
    """The sum of ``signals``, each padded with silence to the longest."""
    arrays = [np.asarray(signal, dtype=np.float32) for signal in signals]
    out = np.zeros(max((a.size for a in arrays), default=0), dtype=np.float32)
    for a in arrays:
        out[: a.size] += a
    return out
