"""Voice intents applied to a drive and its lights, and the listen loop that feeds them.

:class:`VoiceDispatcher` takes each :class:`~rl_hardware.voice.speech.Transcript` and acts on it;
:func:`listen` is one step of the loop: read a frame, hand it to the recogniser, dispatch what comes
back, then keep the current command alive. The rules keep a stop independent of the speech model:

1. **A stop is believed; a move must convince.** A transcript with a stop word
   (:func:`~rl_hardware.voice.intents.is_stop`, with the settings' ``stop_words``) halts the drive
   as soon as it arrives: partial or final, at any confidence, with or without the wake word. A
   move, a resume or the lights need a final transcript whose confidence reaches ``min_confidence``
   (an unscored one only with ``allow_unscored``), the wake word and an exact phrase. A false stop
   costs a "resume"; a false move can hit something. How soon a spoken stop arrives is the
   recogniser's, and it is not instant: with Vosk a partial holding the word came with its 240 ms
   decode block on synthetic clips, and the final, the worst case, 0.7 to 1.0 s after the word
   (:mod:`~rl_hardware.voice.vosk_recognizer`; a real voice is still to be measured). A spoken stop
   is a convenience, not the safety path.
2. **A voice command is leased.** A move drives for ``move_lease_ns`` (a turn for ``turn_lease_ns``),
   then the dispatcher commands a stop once. A model that never hears "stop" still cannot keep the
   robot moving.
3. **Only a loop that keeps up feeds the watchdog.** :func:`listen` re-sends the leased command after
   the recogniser has returned, and only when the frame is no more than ``max_lag_ns`` old by then;
   past that it halts. A recogniser that hangs stops the re-sends, and the drive's watchdog stops the
   motors. Lost audio (an overrun) halts, since a stop word may have been in it, and so does an error
   from the microphone or the recogniser.
4. **Voice releases only its own halt.** A resume ends a halt that this dispatcher set while the drive
   was running: a heard stop word, or the loop's own halts (lag, lost audio, an error), which count as
   voice's. The drive's ``halt()`` says whether the call set the latch, under the drive's lock, so a
   halt from another source (a button, a planner) just before voice's is never claimed, and a stop
   heard while already halted is recorded as ignored, not as a halt. The limit: the
   latch is one flag, so a halt another source sets while voice's is in force cannot be seen, and a
   resume would release both, unless the loop saw the drive running in between.
5. **Frames are timed on the dispatcher's clock.** :func:`listen` refuses one from another clock, as
   its lag could not be measured.

The drive's own watchdog and :meth:`~rl_hardware.drive.DifferentialDrive.halt` (a physical stop
button, a planner) stay the safety path; this module adds to them and replaces neither.

Standard library only: the drive and the LED are reached through the structural protocols
:class:`~rl_hardware.motors.DriveLike` and :class:`LightsLike`.
"""

import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import Enum
from typing import NamedTuple, Protocol

from rl_hardware.audio.microphone import FRAME_SAMPLES, AudioFrame, Microphone
from rl_hardware.gpio import Clock
from rl_hardware.motors import DriveLike
from rl_hardware.values import check_positive, check_positive_int, is_number
from rl_hardware.voice.intents import (
    COMMAND_WORDS,
    DEFAULT_WAKE_WORD,
    STOP_WORDS,
    UNKNOWN_WORD,
    Direction,
    Intent,
    Lights,
    Move,
    Resume,
    Stop,
    is_stop,
    normalise,
    parse_intent,
)
from rl_hardware.voice.speech import SpeechRecognizer, Transcript

#: The longest lease a voice command may have: 3 s, 0.6 m at the default 0.2 m/s.
MAX_LEASE_NS = 3_000_000_000


class LightsLike(Protocol):
    """What the dispatcher needs of a light: :class:`~rl_hardware.led.Led` is one."""

    def on(self) -> None: ...

    def off(self) -> None: ...


class Action(Enum):
    """What the dispatcher did."""

    HALT = "halt"
    MOVE = "move"
    LIGHTS = "lights"
    RESUME = "resume"
    LEASE_END = "lease_end"
    IGNORE = "ignore"


class VoiceEvent(NamedTuple):
    """One thing the dispatcher did, or declined to do, and why.

    Attributes:
        time_ns: When, on the dispatcher's clock.
        action: What it did.
        reason: Why, in words.
        transcript: The transcript acted on; None for the loop's own halts and a lease's end.
        intent: The parsed intent, when there was one.
    """

    time_ns: int
    action: Action
    reason: str
    transcript: Transcript | None = None
    intent: Intent | None = None


@dataclass(frozen=True)
class VoiceSettings:
    """How voice commands drive.

    Args:
        forward_speed: A forward or back command's speed, m/s.
        turn_rate: A turn's rate on the spot, rad/s.
        move_lease_ns: How long a forward or back command drives, at most :data:`MAX_LEASE_NS`.
        turn_lease_ns: How long a turn turns (2 s at pi/4 rad/s is about a quarter turn, open loop),
            at most :data:`MAX_LEASE_NS`.
        min_confidence: The least confidence, in [0, 1], for a command other than a stop.
        allow_unscored: Let a transcript with no confidence (None) through the gate.
        wake_word: What a command other than a stop starts with: at least one word, and no stop word
            (every utterance holding it would halt).
        max_lag_ns: How far behind the microphone the loop may fall before it halts.
        stop_words: The words that halt wherever they are heard: at least one, each a single
            normalised word (:func:`~rl_hardware.voice.intents.normalise`), none of them a word of
            the wake word or of a command phrase (``robot back`` would halt), and not ``unk`` (a
            recogniser hears noise as ``[unk]``). Any collection of words; kept as a frozenset. A
            recogniser's grammar takes them from here too
            (:func:`~rl_hardware.voice.intents.grammar_words`).

    Raises:
        ValueError: A value out of its range, not a number, or a bool where a number is due.
    """

    forward_speed: float = 0.2
    turn_rate: float = math.pi / 4
    move_lease_ns: int = 3_000_000_000
    turn_lease_ns: int = 2_000_000_000
    min_confidence: float = 0.6
    allow_unscored: bool = False
    wake_word: str = DEFAULT_WAKE_WORD
    max_lag_ns: int = 250_000_000
    stop_words: frozenset[str] = STOP_WORDS

    def __post_init__(self) -> None:
        for name in ("forward_speed", "turn_rate"):
            check_positive("VoiceSettings", name, getattr(self, name))
        for name in ("move_lease_ns", "turn_lease_ns", "max_lag_ns"):
            check_positive_int("VoiceSettings", name, getattr(self, name))
        for name in ("move_lease_ns", "turn_lease_ns"):
            if getattr(self, name) > MAX_LEASE_NS:
                raise ValueError(
                    f"VoiceSettings {name} must be at most {MAX_LEASE_NS} ns, "
                    f"got {getattr(self, name)!r}."
                )
        value = self.min_confidence
        if not (is_number(value) and 0 <= value <= 1):
            raise ValueError(f"VoiceSettings min_confidence must be in [0, 1], got {value!r}.")
        if not isinstance(self.allow_unscored, bool):
            raise ValueError(
                f"VoiceSettings allow_unscored must be a bool, got {self.allow_unscored!r}."
            )
        wake = self.wake_word
        if not isinstance(wake, str) or not normalise(wake):
            raise ValueError(f"VoiceSettings wake_word must name at least one word, got {wake!r}.")
        object.__setattr__(self, "stop_words", _stop_words(self.stop_words))
        if is_stop(wake, self.stop_words):
            raise ValueError(
                f"VoiceSettings wake_word must not hold one of the stop_words "
                f"{sorted(self.stop_words)}, got {wake!r}."
            )

    def confident(self, transcript: Transcript) -> bool:
        """Whether ``transcript``'s confidence passes the gate for a command other than a stop."""
        if transcript.confidence is None:
            return self.allow_unscored
        return transcript.confidence >= self.min_confidence

    def intent_of(self, transcript: Transcript) -> Intent | None:
        """What a dispatcher with these settings would act on ``transcript`` as, whatever the drive's
        state: :class:`~rl_hardware.voice.intents.Stop` for any transcript holding a stop word;
        otherwise a final, confident transcript's command; otherwise None."""
        if is_stop(transcript.text, self.stop_words):
            return Stop()
        if not transcript.final or not self.confident(transcript):
            return None
        return parse_intent(transcript.text, self.wake_word, self.stop_words)


def _stop_words(words: object) -> frozenset[str]:
    """``words`` as a frozenset of stop words, checked as :class:`VoiceSettings` documents (the wake
    word is checked against them by the settings).

    Raises:
        ValueError: Not a collection of single normalised words, empty, or sharing a word with a
            command phrase.
    """
    if isinstance(words, str | bytes) or not isinstance(words, Iterable):
        raise ValueError(f"VoiceSettings stop_words must be a collection of words, got {words!r}.")
    found = frozenset(words)
    if not found:
        raise ValueError("VoiceSettings stop_words must name at least one word.")
    for word in found:
        if not isinstance(word, str) or normalise(word) != word or len(word.split()) != 1:
            raise ValueError(
                f"VoiceSettings stop_words must be single lower-case words, got {word!r}."
            )
    shared = found & COMMAND_WORDS
    if shared:
        raise ValueError(
            f"VoiceSettings stop_words must not be words of a command, got {sorted(shared)}."
        )
    unknown = normalise(UNKNOWN_WORD)
    if unknown in found:
        raise ValueError(
            f"VoiceSettings stop_words must not hold {unknown!r}: a recogniser hears noise as "
            f"{UNKNOWN_WORD!r}."
        )
    return found


class _Lease(NamedTuple):
    v: float
    omega: float
    until_ns: int


@dataclass
class VoiceDispatcher:
    """Applies transcripts to a drive and, optionally, its lights; see the module's rules.

    Args:
        drive: The drive to command; a :class:`~rl_hardware.drive.DifferentialDrive` is one.
        clock: Times the leases and the events: the drive's and the microphone's clock.
        settings: Speeds, leases and the gate.
        lights: The light that "lights on" and "lights off" switch; None for none.
    """

    drive: DriveLike
    clock: Clock
    settings: VoiceSettings = field(default_factory=VoiceSettings)
    lights: LightsLike | None = None
    #: Everything done or declined, in order.
    events: list[VoiceEvent] = field(default_factory=list, init=False)
    _lease: _Lease | None = field(default=None, init=False)
    _voice_halted: bool = field(default=False, init=False)

    @property
    def lease_active(self) -> bool:
        """Whether a voice command is still driving."""
        return self._lease is not None

    def _record(
        self,
        action: Action,
        reason: str,
        transcript: Transcript | None = None,
        intent: Intent | None = None,
    ) -> None:
        self.events.append(VoiceEvent(self.clock.now_ns(), action, reason, transcript, intent))

    def _sync(self) -> None:
        # A halt voice set is over once the drive runs again; a later halt is someone else's.
        if not self.drive.halted:
            self._voice_halted = False

    def _halt(self) -> bool:
        """Halt the drive and end the lease; returns whether this halt set the drive's latch, which
        is then voice's to release. The drive answers in the same locked call that sets it, so a halt
        from another source just before cannot be claimed."""
        set_latch = self.drive.halt()
        self._lease = None
        if set_latch:
            self._voice_halted = True
        return set_latch

    def halt(self, reason: str) -> None:
        """The loop's own stop: halt the drive and end the lease, reported once per halt.

        Raises:
            Exception: The drive's halt failed.
        """
        self._sync()
        if self._halt():
            self._record(Action.HALT, reason)

    def handle(self, transcript: Transcript) -> None:
        """Act on ``transcript`` by the module's rules.

        Raises:
            Exception: The drive or the light failed.
        """
        self._sync()
        intent = self.settings.intent_of(transcript)  # the one rule; below, only why not
        match intent:
            case None if not transcript.final:
                return
            case None if not self.settings.confident(transcript):
                self._record(Action.IGNORE, "not confident enough", transcript)
            case None:
                self._record(Action.IGNORE, "no command", transcript)
            case Stop():
                self._stop(transcript, intent)
            case Move():
                self._move(transcript, intent)
            case Lights(on=on):
                self._switch(transcript, intent, on)
            case Resume():
                self._resume(transcript, intent)

    def _stop(self, transcript: Transcript, intent: Stop) -> None:
        # Reported as a halt only when this halt set the latch; otherwise it was already in force.
        if self._halt():
            self._record(Action.HALT, "stop heard", transcript, intent)
        else:
            self._record(Action.IGNORE, "stop heard: already halted", transcript, intent)

    def _move(self, transcript: Transcript, intent: Move) -> None:
        if self.drive.halted:
            resume = " ".join(filter(None, (self.settings.wake_word, "resume")))
            self._record(Action.IGNORE, f'halted: say "{resume}" first', transcript, intent)
            return
        s = self.settings
        v, omega, lease_ns = {
            Direction.FORWARD: (s.forward_speed, 0.0, s.move_lease_ns),
            Direction.BACK: (-s.forward_speed, 0.0, s.move_lease_ns),
            Direction.LEFT: (0.0, s.turn_rate, s.turn_lease_ns),
            Direction.RIGHT: (0.0, -s.turn_rate, s.turn_lease_ns),
        }[intent.direction]
        self._lease = _Lease(v, omega, self.clock.now_ns() + lease_ns)
        self.drive.command(v, omega)
        reason = f"{intent.direction.value} for {lease_ns / 1e9:g} s"
        self._record(Action.MOVE, reason, transcript, intent)

    def _switch(self, transcript: Transcript, intent: Lights, on: bool) -> None:
        if self.lights is None:
            self._record(Action.IGNORE, "no lights", transcript, intent)
            return
        if on:
            self.lights.on()
        else:
            self.lights.off()
        self._record(Action.LIGHTS, "on" if on else "off", transcript, intent)

    def _resume(self, transcript: Transcript, intent: Resume) -> None:
        if not self.drive.halted:
            self._record(Action.IGNORE, "not halted", transcript, intent)
        elif not self._voice_halted:
            self._record(Action.IGNORE, "halted by another source", transcript, intent)
        else:
            self.drive.resume()
            self._voice_halted = False
            self._record(Action.RESUME, "resumed", transcript, intent)

    def refresh(self) -> None:
        """Re-send the leased command, feeding the drive's watchdog; at the lease's end command a
        stop once. A halt from any source ends the lease.

        Raises:
            Exception: The drive failed.
        """
        self._sync()
        lease = self._lease
        if lease is None:
            return
        if self.drive.halted:
            self._lease = None
        elif self.clock.now_ns() < lease.until_ns:
            self.drive.command(lease.v, lease.omega)
        else:
            self._lease = None
            self.drive.command(0.0, 0.0)
            self._record(Action.LEASE_END, "lease over")


def listen(
    mic: Microphone,
    recognizer: SpeechRecognizer,
    dispatcher: VoiceDispatcher,
    samples: int = FRAME_SAMPLES,
) -> AudioFrame:
    """One step of the listen loop: read a frame, recognise it, dispatch, keep the command alive.

    A frame timed on another clock than the dispatcher's is refused, as its lag cannot be measured.
    Lost audio halts before the frame is recognised, and again after it, so that only a resume heard
    in a later frame releases that halt. After the frame, the leased command is re-sent only if
    the loop is no more than ``max_lag_ns`` behind the frame's end; past that the drive is halted
    and nothing is re-sent.

    Returns:
        The frame read.

    Raises:
        BaseException: What the microphone, the recogniser or the drive raised, after a halt (a
            failure of the halt itself is noted on it).
    """
    try:
        frame = mic.read(samples)
        if frame.clock_id != dispatcher.clock.clock_id:
            raise ValueError(
                f"The frame is timed on clock {frame.clock_id}, not the dispatcher's "
                f"({dispatcher.clock.clock_id}): its lag cannot be checked."
            )
        if frame.dropped:
            dispatcher.halt(f"audio lost: {frame.dropped} samples dropped")
        for transcript in recognizer.accept(frame):
            dispatcher.handle(transcript)
        lag_ns = dispatcher.clock.now_ns() - frame.end_ns
        if lag_ns > dispatcher.settings.max_lag_ns:
            dispatcher.halt(f"recognition {lag_ns / 1e6:.0f} ms behind the microphone")
        elif frame.dropped:  # again, after a resume heard in this frame: a lost stop may follow it
            dispatcher.halt("audio lost: a resume heard with it does not count")
        else:
            dispatcher.refresh()
    except BaseException as error:
        try:
            dispatcher.halt(f"error: {error!r}")
        except Exception as halt_error:  # the first error is the one to raise
            error.add_note(f"The drive's halt also failed: {halt_error!r}")
        raise
    return frame
