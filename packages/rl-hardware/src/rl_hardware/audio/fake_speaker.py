"""A speaker without a device: it records each clip with its time on a clock.

:class:`FakeSpeaker` implements :class:`~rl_hardware.audio.speaker.Speaker` for tests and the
virtual robot. A clip "plays" for its own length on the clock. :attr:`~FakeSpeaker.errors` makes a
call raise, and :attr:`~FakeSpeaker.hang` makes a clip never end.

Standard library only.
"""

from typing import NamedTuple, Self

from rl_hardware.audio.microphone import DEFAULT_FORMAT, AudioFormat
from rl_hardware.audio.speaker import Clip, SpeakerError
from rl_hardware.gpio import Clock


class Played(NamedTuple):
    """A clip a :class:`FakeSpeaker` was given.

    Attributes:
        start_ns: When it started, on the speaker's clock.
        clip: The clip.
        cut_ns: When it was cut before its end; None when it was not.
    """

    start_ns: int
    clip: Clip
    cut_ns: int | None


class FakeSpeaker:
    """Records what it plays, timed on ``clock``.

    Args:
        clock: The robot's clock.
        fmt: The format of the clips it plays.
    """

    def __init__(self, clock: Clock, fmt: AudioFormat = DEFAULT_FORMAT) -> None:
        self._clock = clock
        self._format = fmt
        self._playing = False
        self._closed = False
        #: Every clip given to :meth:`play`, in order.
        self.played: list[Played] = []
        #: What :meth:`play`, :meth:`poll` or :meth:`stop` raises, by the call's name.
        self.errors: dict[str, BaseException] = {}
        #: Whether a clip never ends by itself, as on a hung device.
        self.hang = False

    @property
    def format(self) -> AudioFormat:
        """The format of the clips it plays."""
        return self._format

    def play(self, clip: Clip) -> None:
        """Record ``clip`` as playing from now, cutting the one playing.

        Raises:
            ValueError: The clip is in another format than the speaker's.
            SpeakerError: The speaker is closed.
        """
        self._check("play")
        if clip.format != self._format:
            raise ValueError(
                f"The speaker plays {self._format.sample_rate} Hz clips, got "
                f"{clip.format.sample_rate} Hz: make it with load_clip(path, speaker.format)."
            )
        self._cut()
        self.played.append(Played(self._clock.now_ns(), clip, None))
        self._playing = True

    def poll(self) -> bool:
        """Whether the last clip still plays.

        Raises:
            SpeakerError: The speaker is closed.
        """
        self._check("poll")
        self._playing = self._playing and self._still()
        return self._playing

    def stop(self) -> None:
        """Cut the clip playing."""
        if "stop" in self.errors:
            raise self.errors["stop"]
        self._cut()

    def _check(self, call: str) -> None:
        if call in self.errors:
            raise self.errors[call]
        if self._closed:
            raise SpeakerError("The fake speaker is closed.")

    def _still(self) -> bool:
        last = self.played[-1]
        return self.hang or self._clock.now_ns() < last.start_ns + last.clip.duration_ns

    def _cut(self) -> None:
        if self._playing and self._still():
            self.played[-1] = self.played[-1]._replace(cut_ns=self._clock.now_ns())
        self._playing = False

    def close(self) -> None:
        """Cut the clip playing; playing afterwards raises. Calling it again does nothing."""
        self._cut()
        self._closed = True

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
