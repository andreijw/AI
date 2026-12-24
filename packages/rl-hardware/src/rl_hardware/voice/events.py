"""What the voice listener posts to the robot's loop: a stop, its own failure, a heard transcript, a
heartbeat, its end.

The listener (:mod:`~rl_hardware.voice.listener`) turns transcripts into these events and posts them
to the run's :class:`~rl_hardware.runtime.contract.Inbox`; the loop's
:class:`~rl_hardware.voice.source.VoiceSource` folds them into its request each tick.

- :class:`VoiceHalt`: a stop word heard. Posted **once** per stop, never also as :class:`Heard`, and
  always **before** the listener halts the drive itself (the runtime's rule for a direct halt).
- :class:`VoiceFault`: the listener failing (lag, lost audio, an error, a frame on another clock, no
  frame done for ``max_lag_ns``), every time it fails; on the first of a run of failures it halts
  the drive itself, after posting. The run ends once the listener has recovered (1 s of frames heard
  whole and in time). Not a stop: no source asks for that halt, so the arbiter holds it as the
  drive's, and the keys' Home lifts it.
- :class:`Heard`: every other final transcript, with its intent, or None and the reason; a resume or
  a move heard while the listener is failing has none.
- :class:`Listened`: after each frame, when it ends; the heartbeat that shows the listener keeps up.
- :class:`ListenFailed`: the listener's error, the original exception; the thread then ends, and the
  run goes on for the other sources.

Each carries the listener's time, on the clock the listener, its microphone and the runner share,
so a record shows when the speech was recognised, not when the next tick ran.

:class:`~rl_hardware.voice.dispatcher.Action` and :class:`~rl_hardware.voice.dispatcher.VoiceEvent`
(what a source did, and why) are re-exported from here: they move here once the old dispatcher is
removed.

Standard library and :mod:`rl_hardware.voice`'s portable modules only.
"""

from dataclasses import dataclass

from rl_hardware.voice.dispatcher import Action, VoiceEvent
from rl_hardware.voice.intents import Intent
from rl_hardware.voice.speech import Transcript

__all__ = ["Action", "Heard", "ListenFailed", "Listened", "VoiceEvent", "VoiceFault", "VoiceHalt"]


@dataclass(frozen=True)
class VoiceHalt:
    """A stop word heard: posted before the listener halts the drive.

    Attributes:
        time_ns: When, on the listener's clock.
        reason: Why: ``"stop heard"``.
        transcript: The transcript holding the stop word.
    """

    time_ns: int
    reason: str
    transcript: Transcript | None = None


@dataclass(frozen=True)
class VoiceFault:
    """The listener failing: posted each time, and before the halt when it halts the drive.

    Attributes:
        time_ns: When, on the listener's clock.
        reason: Why: ``"audio lost: ..."``, ``"recognition N ms behind the microphone"``,
            ``"not listening: no frame in N ms"`` or ``"error: ..."``.
        halted: Whether the listener halted the drive for it: only for the first of a run of
            failures, which ends once the listener has recovered.
    """

    time_ns: int
    reason: str
    halted: bool


@dataclass(frozen=True)
class Heard:
    """A final transcript that is not a stop.

    Attributes:
        time_ns: When it was heard, on the listener's clock.
        transcript: What was heard.
        intent: The command it is, or None.
        reason: With no intent, why not: ``"not confident enough"``, ``"no command"`` or, for a
            resume or a move, ``"heard while the listener is failing"``.
    """

    time_ns: int
    transcript: Transcript
    intent: Intent | None
    reason: str = ""


@dataclass(frozen=True)
class Listened:
    """A frame heard to its end: the listener's heartbeat.

    Attributes:
        end_ns: When the frame's capture ended, on the listener's clock.
    """

    end_ns: int


@dataclass(frozen=True)
class ListenFailed:
    """The listener failed, and its thread ends: an error in the thread, which halted the drive
    unless the listener was failing already (a run of failures halts once), or a halt that failed
    in its watch (the thread then ends after its frame). The run goes on for the other sources.

    Attributes:
        error: What it raised, the original exception.
    """

    error: BaseException
