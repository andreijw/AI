"""Voice's lines, as the tools print them: what voice did, timed, with what was heard.

The ``listen`` tool (:mod:`rl_hardware.voice.cli`) and the virtual robot's ``--voice``
(:mod:`rl_hardware.virtual.voice`) print each of voice's records
(:class:`~rl_hardware.voice.events.VoiceEvent`) the same way, with :func:`voice_line`:
``   1.00 s  move      forward for 3 s  ("robot forward" conf 0.90)``, and the speech's delay when the
recogniser gave its end. A :class:`VoiceLog` hands a source's records over once each, with the two
lines that are not records: a stop heard again while voice's stop holds, and the first of a run of
the listener's failures while it holds (one halt is recorded for a run of halts).

Standard library and :mod:`rl_hardware.voice`'s portable modules only.
"""

from collections.abc import Iterable, Sequence

from rl_hardware.voice.events import Action, VoiceEvent, VoiceFault, VoiceHalt
from rl_hardware.voice.speech import Transcript

_NS_PER_S = 1_000_000_000


def at(time_ns: int, start_ns: int) -> str:
    """A line's time: seconds since ``start_ns``, in seven columns."""
    return f"{(time_ns - start_ns) / _NS_PER_S:7.2f} s"


def after_speech_ns(transcript: Transcript, now_ns: int) -> int | None:
    """How long after ``transcript``'s speech ended ``now_ns`` is; None when the end is unknown."""
    return None if transcript.speech_end_ns is None else now_ns - transcript.speech_end_ns


def speech_delay(transcript: Transcript, now_ns: int) -> str:
    """``  0.86 s after the speech ended``, or nothing when the speech's end is unknown."""
    delay = after_speech_ns(transcript, now_ns)
    return "" if delay is None else f"  {delay / _NS_PER_S:.2f} s after the speech ended"


def voice_line(event: VoiceEvent, start_ns: int = 0) -> str:
    """``event`` as a line: its time from ``start_ns``, its action, its reason, and the transcript
    acted on with its confidence and its delay after the speech."""
    line = f"{at(event.time_ns, start_ns)}  {event.action.value:<9} {event.reason}"
    if event.transcript is not None:
        line += f'  ("{event.transcript.text}"'
        if event.transcript.confidence is not None:
            line += f" conf {event.transcript.confidence:.2f}"
        line += f"){speech_delay(event.transcript, event.time_ns)}"
    return line


class VoiceLog:
    """Hands over a voice source's records once each (see the module docstring).

    Args:
        events: The source's records, a list it appends to
            (:attr:`VoiceSource.events <rl_hardware.voice.source.VoiceSource.events>`).
    """

    def __init__(self, events: Sequence[VoiceEvent]) -> None:
        self._events = events
        self._shown = 0

    def new(self, posted: Iterable[object]) -> tuple[list[VoiceEvent], list[VoiceEvent]]:
        """The records since the last call, and from this tick's ``posted`` events the ones that
        are no record: each stop heard again (``<why> again: already halted``) and each failure
        that halted (``<why>: already halted``) that the records do not hold."""
        new = list(self._events[self._shown :])
        self._shown = len(self._events)
        recorded = {(event.time_ns, event.transcript) for event in new}
        again = []
        for event in posted:
            if isinstance(event, VoiceHalt):
                reason, transcript = f"{event.reason} again: already halted", event.transcript
            elif isinstance(event, VoiceFault) and event.halted:  # the first of a run
                reason, transcript = f"{event.reason}: already halted", None
            else:
                continue
            if (event.time_ns, transcript) not in recorded:  # a stop's transcript is only halted
                again.append(VoiceEvent(event.time_ns, Action.HALT, reason, transcript))
        return new, again
