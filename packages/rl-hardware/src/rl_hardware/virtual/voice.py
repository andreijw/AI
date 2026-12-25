"""The virtual robot's ``--voice``: phrases heard at set times, through voice's own listener and step.

A voice script has one phrase per line, ``<seconds> <phrase ...> [@<confidence>] [@partial]``::

    # Blank lines and lines starting with # are skipped; the default confidence is 0.9.
    0.5  robot lights on
    1    robot forward          # a comment is the recording's caption
    2.5  stop @0.3 @partial     # an unsure partial stop still halts

A phrase's time is when the recogniser returns it, from the run's start (a real recogniser returns a
final 0.7 to 1.0 s after the speech ends), not when it was spoken. The times are in order, as a key
script's (:func:`~rl_hardware.virtual.key_script.timed_lines`); a phrase is free text, so a phrase
that is no command is heard as one (``ignore    no command``).

:func:`speaking` builds voice's parts on the virtual robot as a robot runs them: a
:class:`~rl_hardware.audio.virtual_microphone.VirtualMicrophone` (no noise: the scripted recogniser
does not listen to the audio), a :class:`~rl_hardware.voice.fake_speech.ScriptedRecognizer` keeping
no frames, the :class:`~rl_hardware.voice.listener.VoiceListener` that halts the drive at once on a
stop, and the :class:`~rl_hardware.voice.source.VoiceSource` that leases, resumes and lights through
the arbiter. The listener runs in the runner's wait (:func:`~rl_hardware.voice.listener.listening_world`):
a thread cannot share the virtual clock. So every action scheduled on the clock (the physics, the
drive's tick, a recording's frames, the viewer's pacing, a key script) runs inside the microphone's
read, and an error there comes out of the listener: :class:`ClosingWorld` closes the robot on it, as
:meth:`VirtualRobot.advance <rl_hardware.virtual.robot.VirtualRobot.advance>` does, and the run ends
with it (the maintainer's decision, 2026-12-23: voice's own errors cannot be told from the world's
there, so the rule that a run with the keys goes on after a listener error does not apply here).

A phrase is heard with the 20 ms frame that ends at or after its time, and acted on at the runner's
next tick (:func:`acting_tick_ns`); a stop halts the drive in its frame, before that tick.
:func:`ends_on_a_stop` finds a script that leaves voice's stop holding, which only voice lifts.
:class:`VoiceLines` prints voice's lines as the ``listen`` tool does (:mod:`rl_hardware.voice.lines`),
and :func:`play_captions` shows each phrase in a recording's caption.

:func:`voice_tasks` is where voice meets the task list: the executive's function for
:class:`~rl_hardware.voice.events.Heard` (its ``event_tasks``), handing a heard
:class:`~rl_hardware.voice.intents.GoTo` or :class:`~rl_hardware.voice.intents.Explore` to the
run's builders, which know nothing of voice (:func:`~rl_hardware.runtime.localize.go_to_order`,
:func:`~rl_hardware.runtime.explore.explore_order`). Voice's tasks replace the running task (the
maintainer's decision, 2026-12-24).
"""

from collections.abc import Callable, Sequence
from functools import partial
from typing import NamedTuple, Protocol

from rl_hardware.audio.microphone import DEFAULT_FORMAT, FRAME_SAMPLES, Microphone
from rl_hardware.audio.virtual_microphone import VirtualMicrophone
from rl_hardware.gpio import Clock
from rl_hardware.motors import Halts
from rl_hardware.runtime import Inbox, Order, Outputs, RobotStep, Sensors, Task
from rl_hardware.runtime.executive import EventTask
from rl_hardware.virtual.key_script import timed_lines
from rl_hardware.voice.events import Heard
from rl_hardware.voice.fake_speech import ScriptedRecognizer
from rl_hardware.voice.intents import Explore, GoTo, Resume, Stop
from rl_hardware.voice.lines import VoiceLog, voice_line
from rl_hardware.voice.listener import ListeningWorld, VoiceListener, listening_world
from rl_hardware.voice.settings import VoiceSettings
from rl_hardware.voice.source import VoiceSource
from rl_hardware.voice.speech import SpeechRecognizer, Transcript

#: A phrase's confidence when its line gives none: over the default gate of 0.6.
DEFAULT_CONFIDENCE = 0.9
#: The option that makes a phrase a partial transcript.
PARTIAL = "@partial"
#: How long a frame of the virtual microphone is: a phrase is heard at the end of the frame that
#: holds it (20 ms).
FRAME_NS = -(-FRAME_SAMPLES * 1_000_000_000 // DEFAULT_FORMAT.sample_rate)


class Phrase(NamedTuple):
    """A line of a voice script: the transcript, timed from the script's start, and its caption
    (the line's comment, or the phrase in quotes)."""

    transcript: Transcript
    caption: str


def parse_voice_script(text: str) -> list[Phrase]:
    """The phrases of a voice script (see the module docstring).

    Raises:
        ValueError: A malformed line, named by its number from 1.
    """
    phrases = []
    for line in timed_lines(text, "phrase"):
        words: list[str] = []
        confidence: float | None = None
        final, options = True, False
        for token in line.tokens:
            if not token.startswith("@"):
                if options:
                    raise ValueError(
                        f"line {line.number}: {token!r} after an option: the options come after "
                        "the phrase."
                    )
                words.append(token)
                continue
            options = True
            if token == PARTIAL:
                if not final:
                    raise ValueError(f"line {line.number}: {PARTIAL} twice.")
                final = False
            elif confidence is not None:
                raise ValueError(f"line {line.number}: a second confidence, {token!r}.")
            else:
                confidence = _confidence(token, line.number)
        if not words:
            raise ValueError(f"line {line.number}: no phrase before the options.")
        phrase = " ".join(words)
        confidence = DEFAULT_CONFIDENCE if confidence is None else confidence
        transcript = Transcript(phrase, confidence, final, line.time_ns)
        phrases.append(Phrase(transcript, line.comment or f'"{phrase}"'))
    return phrases


def _confidence(token: str, number: int) -> float:
    try:
        value = float(token[1:])
    except ValueError:
        raise ValueError(
            f"line {number}: unknown option {token!r} (a confidence such as @0.8, or {PARTIAL})."
        ) from None
    if not 0.0 <= value <= 1.0:  # NaN fails it too
        raise ValueError(f"line {number}: a confidence is from 0 to 1, not {token!r}.")
    return value


def acting_tick_ns(time_ns: int, period_ns: int, frame_ns: int = FRAME_NS) -> int:
    """When a phrase at ``time_ns`` from the run's start is acted on: heard with the first frame
    that ends at or after it (the first ends one frame in), then taken at the next tick of
    ``period_ns`` at or after that (the runner's wait hears the frames that end by its tick)."""
    heard_ns = max(1, -(-time_ns // frame_ns)) * frame_ns
    return -(-heard_ns // period_ns) * period_ns


def ends_on_a_stop(
    phrases: Sequence[Phrase], period_ns: int, settings: VoiceSettings | None = None
) -> int | None:
    """The time of the stop a script leaves holding, or None: a stop with no resume acted on at a
    later tick. A resume acted on in the stop's own tick is refused (a stop in the tick wins), and
    a resume or a stop is what the listener's rule makes of it (:meth:`VoiceSettings.intent_of
    <rl_hardware.voice.settings.VoiceSettings.intent_of>`): a stop at any confidence, a resume only
    when final and confident."""
    settings = VoiceSettings() if settings is None else settings
    holding: tuple[int, int] | None = None  # the stop's tick and its time
    for phrase in phrases:
        intent = settings.intent_of(phrase.transcript)
        tick_ns = acting_tick_ns(phrase.transcript.timestamp_ns, period_ns)
        if isinstance(intent, Stop):
            holding = (tick_ns, phrase.transcript.timestamp_ns)
        elif isinstance(intent, Resume) and holding is not None and tick_ns > holding[0]:
            holding = None
    return None if holding is None else holding[1]


def voice_tasks(
    go_to: Callable[[str], Order], explore: Callable[[tuple[Task, ...]], Order]
) -> EventTask:
    """The executive's function for :class:`~rl_hardware.voice.events.Heard`: a go-to to a place
    is ``go_to(name)`` (:data:`~rl_hardware.voice.intents.HOME` is the start pose's name,
    ``"start"``), an exploration ``explore(remaining)``; anything else, voice's own or heard with no
    intent, is no order (None)."""

    def heard(event: object, remaining: tuple[Task, ...]) -> Order | None:
        if not isinstance(event, Heard):
            return None
        match event.intent:
            case GoTo(place=place):
                return go_to(place)
            case Explore():
                return explore(remaining)
        return None

    return heard


class _Robot(Protocol):
    """What :func:`speaking` needs of the virtual robot: its clock, its drive, its world and its
    close."""

    @property
    def clock(self) -> Clock: ...

    @property
    def drive(self) -> Halts: ...

    def advance(self, duration_ns: int) -> None: ...

    def close(self) -> None: ...


class ClosingWorld:
    """The listening world (:func:`~rl_hardware.voice.listener.listening_world`), closing ``robot``
    on any error and raising it, as :meth:`VirtualRobot.advance
    <rl_hardware.virtual.robot.VirtualRobot.advance>` does: the microphone's read sleeps the clock
    directly, so the world's own errors come out of the listener, past the robot's close."""

    def __init__(self, robot: _Robot, listening: ListeningWorld) -> None:
        self._robot = robot
        self._listening = listening

    @property
    def clock(self) -> Clock:
        """The robot's clock."""
        return self._robot.clock

    def advance(self, duration_ns: int) -> None:
        """Hear the frames that end within ``duration_ns`` and advance the world the rest.

        Raises:
            BaseException: What the listener or the world raised; the robot is closed first.
        """
        try:
            self._listening.advance(duration_ns)
        except BaseException:
            self._robot.close()
            raise


def _timed_from(start_ns: int, said: Transcript) -> Transcript:
    """``said``, its times counted from the script's start, on the robot's clock."""
    speech_end_ns = said.speech_end_ns
    return said._replace(
        timestamp_ns=start_ns + said.timestamp_ns,
        speech_end_ns=None if speech_end_ns is None else start_ns + speech_end_ns,
    )


class Speaking(NamedTuple):
    """Voice on the virtual robot, from :func:`speaking`.

    Attributes:
        source: Voice's step, for the arbiter at user priority.
        world: The world the runner waits on, listening.
        recognizer: The recogniser.
        inbox: Where the listener posts: the run's.
    """

    source: VoiceSource
    world: ClosingWorld
    recognizer: SpeechRecognizer
    inbox: Inbox


def speaking(
    robot: _Robot,
    inbox: Inbox,
    script: Sequence[Transcript] = (),
    *,
    light: str | None = None,
    settings: VoiceSettings | None = None,
    recognizer: SpeechRecognizer | None = None,
    mic: Microphone | None = None,
    own_sound: Callable[[int], bool] | None = None,
) -> Speaking:
    """Voice's parts on ``robot``, built at the run's start (see the module docstring).

    Args:
        robot: The virtual robot.
        inbox: The run's inbox: the listener posts there.
        script: The transcripts, timed from now (the run's start).
        light: The light, by its name in the run's bundle, that "lights on" and "lights off" switch.
        settings: The gate, the wake word, the speeds and leases; None for the defaults.
        recognizer: Hears the frames; None for a :class:`ScriptedRecognizer` of ``script`` that
            keeps no frames.
        mic: The microphone, on the robot's clock from now; None for a
            :class:`VirtualMicrophone` without noise.
        own_sound: Whether the robot was sounding at a time on its clock, so that voice ignores
            its own sounds: the run's ``bundle.sound_log.covers``. None gates nothing.
    """
    settings = VoiceSettings() if settings is None else settings
    start_ns = robot.clock.now_ns()
    if recognizer is None:
        timed = [_timed_from(start_ns, said) for said in script]
        recognizer = ScriptedRecognizer(timed, record_frames=False)
    mic = VirtualMicrophone(robot.clock) if mic is None else mic
    listener = VoiceListener(
        robot.drive, robot.clock, settings, post=inbox.post, own_sound=own_sound
    )
    source = VoiceSource(settings, light=light)
    world = ClosingWorld(robot, listening_world(robot, mic, recognizer, listener))
    return Speaking(source, world, recognizer, inbox)


class _Out(Protocol):
    def write(self, text: str, /) -> int: ...


class VoiceLines:
    """A robot step that writes voice's lines to ``out`` after ``step``, as the ``listen`` tool
    prints them without its duties (:func:`~rl_hardware.voice.lines.voice_line`): what voice did,
    then a stop heard again or a failure while voice's stop holds. Inside
    :class:`~rl_hardware.virtual.cli.ArbiterLines`, they come before the arbiter's lines of their
    tick.

    Args:
        step: The step that drives.
        source: Voice's step, whose records are written.
        out: Where the lines go.
    """

    def __init__(self, step: RobotStep, source: VoiceSource, out: _Out) -> None:
        self._step = step
        self._log = VoiceLog(source.events)
        self._out = out

    def step(self, now_ns: int, sensors: Sensors) -> Outputs:
        """``step``'s outputs, after writing voice's lines of this tick."""
        outputs = self._step.step(now_ns, sensors)
        new, again = self._log.new(sensors.events)
        for event in (*new, *again):
            print(voice_line(event), file=self._out)
        return outputs


class _Scheduling(Protocol):
    def now_ns(self) -> int: ...

    def schedule(self, time_ns: int, action: Callable[[], None]) -> None: ...


def play_captions(
    clock: _Scheduling, phrases: Sequence[Phrase], on_caption: Callable[[str], None]
) -> None:
    """Pass each phrase's caption to ``on_caption`` at its time from now on ``clock``, as a key
    script's captions are (:func:`~rl_hardware.virtual.key_script.play_keys`)."""
    start = clock.now_ns()
    for phrase in phrases:
        clock.schedule(start + phrase.transcript.timestamp_ns, partial(on_caption, phrase.caption))
