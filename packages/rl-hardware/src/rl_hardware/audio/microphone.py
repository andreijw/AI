"""The interface a microphone implements: blocking reads of 16-bit PCM frames at a sample rate.

A :class:`Microphone` (a real device's backend, or a virtual one on a
:class:`~rl_hardware.fake_gpio.VirtualClock`) hands out :class:`AudioFrame` objects: a run of samples,
the time the first was captured on a named clock, and how many samples an overrun lost just before
it. A read blocks until its last sample has been captured and never returns fewer samples than asked
for; a reader that falls behind gets buffered audio at once, and one that falls further behind than
the backend's buffer loses the oldest audio, which the next frame's ``dropped`` reports.

The samples are signed 16-bit little-endian mono PCM, as bytes: what ALSA's ``S16_LE`` capture and
the common offline recognisers take. Sample times are whole nanoseconds by integer arithmetic on the
sample index (:meth:`AudioFormat.ns_at`), so a stream's timestamps never drift, at 44.1 kHz too. A
real device's capture times are estimates: consecutive frames may overlap or leave a small gap where a
backend corrects its estimate (the arecord backend's notes say by how much), so a reader takes each
frame's own times rather than the previous frame's end.

Standard library only, like :mod:`~rl_hardware.gpio` and :mod:`~rl_hardware.range_finder`.
"""

from dataclasses import dataclass
from typing import NamedTuple, Protocol, Self, runtime_checkable

from rl_hardware.values import check_positive_int

#: Bytes per sample: signed 16-bit little-endian PCM.
SAMPLE_WIDTH = 2
#: Samples per frame at :data:`DEFAULT_FORMAT`: 20 ms, the drive's control period.
FRAME_SAMPLES = 320

_NS_PER_S = 1_000_000_000


class MicrophoneError(RuntimeError):
    """A microphone is closed, or its device failed."""


@dataclass(frozen=True)
class AudioFormat:
    """A stream's sample rate and channel count; samples are 16-bit signed little-endian.

    Args:
        sample_rate: Samples per second per channel (a positive whole number).
        channels: 1: mono only for now.

    Raises:
        ValueError: The rate is not a positive whole number, or ``channels`` is not 1.
    """

    sample_rate: int
    channels: int = 1

    def __post_init__(self) -> None:
        check_positive_int("AudioFormat", "sample_rate", self.sample_rate)
        if self.channels != 1:
            raise ValueError(f"Only mono audio is supported, got {self.channels!r} channels.")

    def bytes_for(self, samples: int) -> int:
        """The size in bytes of ``samples`` samples."""
        return samples * SAMPLE_WIDTH * self.channels

    def ns_at(self, index: int) -> int:
        """When sample ``index`` starts, in whole nanoseconds after sample 0 (floored)."""
        return index * _NS_PER_S // self.sample_rate


#: 16 kHz mono: what offline speech models expect.
DEFAULT_FORMAT = AudioFormat(16_000)


class AudioFrame(NamedTuple):
    """A run of captured samples.

    Attributes:
        pcm: The samples, signed 16-bit little-endian.
        sample_count: How many samples ``pcm`` holds.
        timestamp_ns: When the first sample was captured, on the clock named by ``clock_id``.
        end_ns: When the frame's capture ended: the time just after its last sample.
        clock_id: The clock the times count on.
        dropped: Samples an overrun lost just before this frame; 0 when none were.
    """

    pcm: bytes
    sample_count: int
    timestamp_ns: int
    end_ns: int
    clock_id: str
    dropped: int = 0


@runtime_checkable
class Microphone(Protocol):
    """A capture device read in frames. Closes its device on :meth:`close`, or on leaving a ``with``
    block, also after an exception."""

    @property
    def format(self) -> AudioFormat:
        """The stream's format."""
        ...

    def read(self, samples: int) -> AudioFrame:
        """Return the next ``samples`` samples, blocking until the last is captured.

        Raises:
            MicrophoneError: The microphone is closed, or the device failed.
        """
        ...

    def close(self) -> None:
        """Release the device; reading afterwards raises."""
        ...

    def __enter__(self) -> Self: ...

    def __exit__(self, *exc_info: object) -> None: ...
