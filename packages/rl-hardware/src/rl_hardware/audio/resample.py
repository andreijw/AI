"""Whole clips from one sample rate to another: a windowed-sinc polyphase filter, without aliasing.

:func:`resample` changes a clip's rate by the rational factor ``L / M`` (from :func:`math.gcd`:
48 kHz to 16 kHz is 1/3, 44.1 kHz to 16 kHz is 160/441). Each output sample is a weighted sum of
the input samples around its time, weighted by a low-pass sinc of cutoff 0.9 times the lower of the
two Nyquist frequencies, 32 zero crossings each side, under a Kaiser window of beta 8.6 (about 80 dB
of stopband). There are ``L`` distinct weight sets, one per phase; each is scaled to sum to 1, so DC
passes with a gain of exactly 1.

The filter is what keeps 8 to 24 kHz hiss and motor whine in a 48 kHz recording out of the speech
band at 16 kHz: a linear interpolation's first stopband sidelobe is only about -13 dB, so it folds
them in. It is for whole clips (recorded WAV files); the live path never resamples, as arecord's
``plughw`` devices deliver 16 kHz themselves.

The clip is taken as silence beyond its ends, so the first and last 32 zero crossings (about 2 ms at
16 kHz) are attenuated. NumPy.
"""

import math

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import ArrayLike, NDArray

from rl_hardware.audio.pcm import one_channel
from rl_hardware.values import check_positive_int

#: Cutoff as a fraction of the lower Nyquist frequency: room for the filter's transition band.
CUTOFF = 0.9
#: Zero crossings of the sinc on each side of its centre.
ZERO_CROSSINGS = 32
#: The Kaiser window's shape: about 80 dB of stopband attenuation.
KAISER_BETA = 8.6
# Output samples computed at once: bounds the gathered windows' memory.
_BLOCK = 4096


def _phase_filters(up: int, down: int) -> tuple[NDArray[np.float64], int]:
    """The ``up`` weight sets, one row per phase, and the half width ``w`` in input samples: output
    sample ``j`` weighs input samples ``n0 - w + 1 .. n0 + w`` with row ``(j * down) % up``, where
    ``n0 = (j * down) // up``."""
    ratio = CUTOFF * min(1.0, up / down)  # cutoff as a fraction of the input's Nyquist frequency
    half_width = ZERO_CROSSINGS / ratio
    w = math.ceil(half_width)
    offsets = np.arange(-w + 1, w + 1)  # input sample n0 + k for k in offsets
    tau = (np.arange(up) / up)[:, None] - offsets[None, :]  # each tap's distance in input samples
    inside = np.abs(tau) <= half_width
    window = np.i0(KAISER_BETA * np.sqrt(np.clip(1 - (tau / half_width) ** 2, 0, 1)))
    taps = np.where(inside, ratio * np.sinc(ratio * tau) * window, 0.0)
    return taps / taps.sum(axis=1, keepdims=True), w


def resample(signal: ArrayLike, from_rate: int, to_rate: int) -> NDArray[np.float32]:
    """``signal``, one channel sampled at ``from_rate``, resampled to ``to_rate``.

    Returns:
        ``ceil(n * to_rate / from_rate)`` samples as ``float32``; a copy when the rates are equal.

    Raises:
        ValueError: A rate is not a positive whole number, or ``signal`` is not one channel of
            finite samples.
    """
    check_positive_int("A resampling's", "from_rate", from_rate)
    check_positive_int("A resampling's", "to_rate", to_rate)
    x = one_channel(signal, "A signal to resample")
    if from_rate == to_rate:
        return x.astype(np.float32)
    g = math.gcd(from_rate, to_rate)
    up, down = to_rate // g, from_rate // g
    filters, w = _phase_filters(up, down)
    count = -(-x.size * up // down)
    # Padded by w on each side, the window of output j starts at padded index n0 + 1.
    windows = sliding_window_view(np.pad(x, w), 2 * w)
    out = np.empty(count, dtype=np.float32)
    for start in range(0, count, _BLOCK):
        position = np.arange(start, min(start + _BLOCK, count)) * down
        first, phase = np.divmod(position, up)
        out[start : start + position.size] = np.einsum(
            "ij,ij->i", windows[first + 1], filters[phase]
        )
    return out
