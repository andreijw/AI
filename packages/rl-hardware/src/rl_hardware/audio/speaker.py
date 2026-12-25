"""The interface a speaker implements, the clips it plays, and the record of when the robot sounded.

A :class:`Speaker` (a fake, :class:`~rl_hardware.audio.fake_speaker.FakeSpeaker`, or a real one,
:class:`~rl_hardware.audio.aplay_speaker.AplaySpeaker`) plays one :class:`Clip` at a time without
blocking: :meth:`~Speaker.play` starts a clip, cutting the one playing, :meth:`~Speaker.poll` feeds
the device and says whether it still plays, and :meth:`~Speaker.stop` cuts it. A clip is 16-bit
signed little-endian PCM with its format, and a speaker refuses one in another format:
:func:`~rl_hardware.audio.clips.load_clip` makes a clip at a speaker's rate.

A :class:`SoundLog` records when the robot was sounding, so that voice can ignore what it hears of
itself: the runner's :class:`~rl_hardware.runtime.sound.SoundPlayer` writes it, and a listener asks
:meth:`~SoundLog.covers` from its own thread.

Standard library only, like :mod:`~rl_hardware.audio.microphone`.
"""

import threading
from collections import deque
from dataclasses import dataclass
from typing import Protocol, Self, runtime_checkable

from rl_hardware.audio.microphone import AudioFormat
from rl_hardware.values import is_whole

#: How long after a sound ends it still counts: the room's echo and the device's delay.
DEFAULT_TAIL_NS = 500_000_000
# Windows a SoundLog keeps: a transcript comes within seconds of its speech.
_WINDOWS = 64


class SpeakerError(RuntimeError):
    """A speaker is closed, or its device failed."""


@dataclass(frozen=True)
class Clip:
    """A sound to play.

    Attributes:
        pcm: The samples, signed 16-bit little-endian.
        format: Their sample rate and channels.

    Raises:
        ValueError: ``pcm`` does not hold a whole number of samples.
    """

    pcm: bytes
    format: AudioFormat

    def __post_init__(self) -> None:
        if len(self.pcm) % self.format.bytes_for(1):
            raise ValueError(f"A clip of {len(self.pcm)} bytes does not hold whole 16-bit samples.")

    @property
    def duration_ns(self) -> int:
        """How long it plays, in whole nanoseconds."""
        return self.format.ns_at(len(self.pcm) // self.format.bytes_for(1))


@runtime_checkable
class Speaker(Protocol):
    """A playback device playing one clip at a time. Closes its device on :meth:`close`, or on
    leaving a ``with`` block, also after an exception."""

    @property
    def format(self) -> AudioFormat:
        """The format of the clips it plays."""
        ...

    def play(self, clip: Clip) -> None:
        """Start ``clip`` without blocking, cutting the one playing.

        Raises:
            ValueError: The clip is in another format than :attr:`format`.
            SpeakerError: The speaker is closed, or the device failed.
        """
        ...

    def poll(self) -> bool:
        """Feed the device, without blocking; True while a clip still plays, or a cut one may still
        be heard.

        Raises:
            SpeakerError: The speaker is closed, or the device failed.
        """
        ...

    def stop(self) -> None:
        """Cut the clip playing, without waiting for the device; with none, do nothing.

        Raises:
            SpeakerError: The device failed.
        """
        ...

    def close(self) -> None:
        """Release the device (which may block while it lets go); playing afterwards raises."""
        ...

    def __enter__(self) -> Self: ...

    def __exit__(self, *exc_info: object) -> None: ...


class SoundLog:
    """When the robot was sounding: windows from a sound's start to its end, and a tail after each.

    Thread-safe: the runner writes it and a listener's thread reads it. Sounds that follow one
    another without an end between them, or within the tail of one, are one window. The newest 64
    windows are kept.

    Args:
        tail_ns: How long after a window ends still counts, in nanoseconds (0 or more).

    Raises:
        ValueError: ``tail_ns`` is not a whole number of at least 0.
    """

    def __init__(self, tail_ns: int = DEFAULT_TAIL_NS) -> None:
        if not (is_whole(tail_ns) and tail_ns >= 0):
            raise ValueError(f"SoundLog tail_ns must be a whole number from 0, got {tail_ns!r}.")
        self._tail_ns = tail_ns
        self._lock = threading.Lock()
        self._ended: deque[tuple[int, int]] = deque(maxlen=_WINDOWS)
        self._open_ns: int | None = None  # when the sound now playing started

    def started(self, now_ns: int) -> None:
        """A sound starts at ``now_ns``; while a window is open already, nothing changes. Within the
        tail of the last window, that window opens again, so a sound restarted again and again keeps
        its first start and does not fill the history."""
        with self._lock:
            if self._open_ns is not None:
                return
            if self._ended and now_ns <= self._ended[-1][1] + self._tail_ns:
                self._open_ns, _ = self._ended.pop()
            else:
                self._open_ns = now_ns

    def ended(self, now_ns: int) -> None:
        """The sound ended at ``now_ns``; with no window open, nothing changes."""
        with self._lock:
            if self._open_ns is not None:
                self._ended.append((self._open_ns, now_ns))
                self._open_ns = None

    def covers(self, time_ns: int) -> bool:
        """Whether the robot was sounding at ``time_ns``, or had stopped at most the tail before."""
        with self._lock:
            if self._open_ns is not None and time_ns >= self._open_ns:
                return True
            return any(start <= time_ns <= end + self._tail_ns for start, end in self._ended)
