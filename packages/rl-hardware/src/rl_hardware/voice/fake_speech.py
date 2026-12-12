"""A recogniser that hears a script: transcripts at set times, and a record of the audio it got.

:class:`ScriptedRecognizer` implements :class:`~rl_hardware.voice.speech.SpeechRecognizer` without a
model, so the dispatcher and the listen loop are tested, and the virtual robot spoken to, before a
speech model is chosen. Each transcript is returned by the first :meth:`~ScriptedRecognizer.accept`
whose frame ends at or after the transcript's ``timestamp_ns``, as a model returns a word once the
audio holding it has arrived. It records every frame it was given, so a test can check what the
microphone delivered, and it can take a set time per frame on the clock, to stand in for a slow model.

Standard library only.
"""

from collections.abc import Iterable
from typing import NamedTuple

from rl_hardware.audio.microphone import AudioFrame
from rl_hardware.gpio import Clock
from rl_hardware.voice.speech import Transcript


class FrameSeen(NamedTuple):
    """A frame a :class:`ScriptedRecognizer` was given, without its samples."""

    timestamp_ns: int
    end_ns: int
    sample_count: int
    dropped: int


class ScriptedRecognizer:
    """Returns ``script``'s transcripts as the frames reach their times.

    Args:
        script: The transcripts, in time order; each is due at its ``timestamp_ns``.
        clock: The clock to spend ``delay_ns`` on; needed only with a delay.
        delay_ns: How long each :meth:`accept` takes, slept on ``clock`` (a blocking call, like a
            driver's: never from an action scheduled on a virtual clock).
        keep_pcm: Keep each frame's samples in :attr:`pcm`.

    Raises:
        ValueError: The script is not in time order, the delay is negative, or a delay has no clock.
    """

    def __init__(
        self,
        script: Iterable[Transcript],
        *,
        clock: Clock | None = None,
        delay_ns: int = 0,
        keep_pcm: bool = False,
    ) -> None:
        self._script = list(script)
        times = [transcript.timestamp_ns for transcript in self._script]
        if times != sorted(times):
            raise ValueError("A recogniser's script must be in time order.")
        if delay_ns < 0:
            raise ValueError(f"A recogniser's delay cannot be negative, got {delay_ns} ns.")
        if delay_ns and clock is None:
            raise ValueError("A recogniser with a delay needs a clock to spend it on.")
        self._clock = clock
        self._delay_ns = delay_ns
        self._keep_pcm = keep_pcm
        self._next = 0
        #: Every frame given to :meth:`accept`, in order.
        self.frames: list[FrameSeen] = []
        #: Their samples, when ``keep_pcm`` is set.
        self.pcm: list[bytes] = []

    def accept(self, frame: AudioFrame) -> list[Transcript]:
        """Record ``frame``, spend the delay, and return the transcripts due by its end."""
        self.frames.append(
            FrameSeen(frame.timestamp_ns, frame.end_ns, frame.sample_count, frame.dropped)
        )
        if self._keep_pcm:
            self.pcm.append(frame.pcm)
        if self._clock is not None and self._delay_ns:
            self._clock.sleep_ns(self._delay_ns)
        due = self._next
        while due < len(self._script) and self._script[due].timestamp_ns <= frame.end_ns:
            due += 1
        heard, self._next = self._script[self._next : due], due
        return heard

    def reset(self) -> None:
        """Nothing to forget: the script is keyed on time, not on the utterance in progress."""
