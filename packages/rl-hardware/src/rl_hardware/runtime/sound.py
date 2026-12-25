"""A speaker's clips advanced each tick: no blocking, no thread.

A :class:`SoundPlayer` is to a :class:`~rl_hardware.audio.speaker.Speaker` what
:class:`~rl_hardware.runtime.lights.PatternPlayer` is to a light: the runner starts a clip a step's
outputs ask for and ticks the player once a period. The player keeps the
:class:`~rl_hardware.audio.speaker.SoundLog` of when the robot was sounding: a window opens before
the speaker is given a clip, and closes on every way its playing stops (it ends, it is cut, the
speaker fails, or it hangs), so voice is never left ignoring everything.

**A speaker's failure** (:class:`~rl_hardware.audio.speaker.SpeakerError`) is counted and kept, not
raised: a lost beep must not stop a robot. Anything else it raises is a bug, and goes on up.

Standard library and :mod:`rl_hardware.audio.speaker` only.
"""

import contextlib

from rl_hardware.audio.speaker import Clip, SoundLog, Speaker, SpeakerError

#: How long past a clip's length a speaker may still say it plays before it is cut.
HUNG_NS = 1_000_000_000


class SoundPlayer:
    """Plays clips on ``speaker``, one tick at a time.

    Args:
        speaker: The speaker it drives.
        log: Where it records when the robot sounded.
    """

    def __init__(self, speaker: Speaker, log: SoundLog) -> None:
        self._speaker = speaker
        self._log = log
        self._playing = False
        self._deadline_ns = 0
        #: How many times the speaker has failed.
        self.failures = 0
        #: Its last failure; None when it has had none.
        self.last_error: SpeakerError | None = None

    @property
    def playing(self) -> bool:
        """Whether a clip is playing."""
        return self._playing

    def start(self, clip: Clip, now_ns: int) -> None:
        """Play ``clip`` from ``now_ns``, cutting the one playing.

        Raises:
            ValueError: The clip is in another format than the speaker's.
        """
        if self._playing:
            self.stop(now_ns)
        self._log.started(now_ns)
        started = False
        try:
            self._speaker.play(clip)
            started = True
        except SpeakerError as error:
            self._failed(error)
            self._cut(now_ns)
        finally:
            if not started:
                self._ended(now_ns)
        if started:
            self._playing = True
            self._deadline_ns = now_ns + clip.duration_ns + HUNG_NS

    def stop(self, now_ns: int) -> None:
        """Cut the clip playing; with none, the speaker is told to stop all the same."""
        try:
            self._speaker.stop()
        except SpeakerError as error:
            self._failed(error)
        finally:
            self._ended(now_ns)

    def tick(self, now_ns: int) -> None:
        """Poll the speaker (every tick, playing or not): close the log once the clip has ended,
        and cut a clip still playing :data:`HUNG_NS` past its length."""
        still = False
        try:
            still = self._speaker.poll()
        except SpeakerError as error:
            self._failed(error)
            self._cut(now_ns)
        finally:
            if not still:
                self._ended(now_ns)
        if self._playing and now_ns >= self._deadline_ns:
            self._failed(SpeakerError("the speaker still plays 1 s past the clip's end"))
            self._cut(now_ns)

    def _cut(self, now_ns: int) -> None:
        """Tell a speaker that has failed to stop, so nothing sounds once the log has closed; a
        second failure adds nothing to the first."""
        try:
            with contextlib.suppress(SpeakerError):
                self._speaker.stop()
        finally:
            self._ended(now_ns)

    def _ended(self, now_ns: int) -> None:
        self._playing = False
        self._log.ended(now_ns)

    def _failed(self, error: SpeakerError) -> None:
        self.failures += 1
        self.last_error = error
