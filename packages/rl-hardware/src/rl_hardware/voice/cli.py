"""``python -m rl_hardware.voice``: the microphones, recorded clips through the speech model, and voice
commands, as a dry run or on the real motors.

- ``devices``: the capture devices ``arecord -l`` lists, by the ``plughw:CARD,DEV`` names to record
  from.
- ``transcribe CLIP.wav ...``: each clip through a :class:`~rl_hardware.audio.virtual_microphone.\
VirtualMicrophone` (resampled to 16 kHz, then :data:`PAD_NS` of silence so the recogniser's endpoint
  can fire) and the Vosk recogniser; prints each transcript, what a dispatcher would act on it as, and
  how long after the speech ended the final came. ``--noise MOTORS.wav`` mixes a recording into
  every clip. A clip named ``<phrase with underscores>__<nn>.wav`` is scored against the intent of
  its phrase (``unknown__<nn>.wav`` expects none); the summary gives the share recognised, the false
  accepts, the stops heard in scored clips where none was said, the stops heard in unscored clips (a
  motor recording alone), the delays and the decoding speed.
- ``listen --drive-config ROBOT.toml``: the listen loop live from a microphone (``--device``, ALSA,
  ``default`` by default) or from WAV clips played in real time (``--wav``), driving a real
  :class:`~rl_hardware.drive.DifferentialDrive`, ramp, watchdog, halt latch and all, on a **fake
  motor board**, with a stand-in light (:class:`StandInLight`): a dry run, which
  prints every :class:`~rl_hardware.voice.dispatcher.VoiceEvent`, how long after the speech it came,
  and the board's duties and the light. The drive settings are required because
  :class:`~rl_hardware.drive.DriveParams` has no defaults and this tool keeps no drive numbers of its
  own. The model loads before
  the microphone starts, so no backlog builds while it loads. After lost audio (the loop has halted)
  arecord is closed and opened again: it under-reports an overrun, so the frames after one look
  older than they are until the capture-time estimate catches up, and a new microphone starts a
  fresh estimate (``--wav`` keeps its microphone, which would otherwise play the clips again). The
  fake board keeps every write, about 100 a second: a dry run of hours holds them all.

- ``listen --drive-config ROBOT.toml --drive``: the same loop on the **real motors**, the MOTORplate of
  the Jetson Orin Nano's header (:mod:`rl_hardware.orin_nano_motorplate`) at the address and channels
  of the drive settings. It prints ``LIVE`` first, with the process's number and how to stop the
  motors if it hangs. It starts halted: nothing moves until ``<wake word> resume`` is heard. It
  refuses what would weaken a stop: ``--wav`` (a recording must not move the robot), a
  ``--min-confidence`` under the default, stop words without "stop", a watchdog outside
  :data:`WATCHDOG_MS` and a period over :data:`MAX_PERIOD_MS`. Every way out, a signal of
  :data:`~rl_hardware.linux_gpio.MOTOR_SIGNALS` included, stops the motors and closes the
  board before the microphone (that can take 2.5 s); a drive whose control thread has died (a motor write failed) ends the
  run. The plate has no failsafe, so a second process (:mod:`rl_hardware.motor_guardian`) stops
  the motors after SIGKILL, a freeze or a crash in native code; without it nothing is driven.
  Nothing senses an obstacle. The light is a stand-in here too.

A spoken stop is not instant (up to about 1 s after the word with Vosk,
:mod:`~rl_hardware.voice.vosk_recognizer`): the physical stop and the drive's watchdog are the safety
path.

``--model`` defaults to ``$RL_VOSK_MODEL``; ``--wake-word``, ``--stop-word`` and
``--min-confidence`` set :class:`~rl_hardware.voice.dispatcher.VoiceSettings`, the same for the
recogniser's grammar and the dispatcher. Exit status 0, 1 when a device, a model or a clip fails, 2 on
a usage error, 130 after Ctrl-C (SIGTERM and SIGHUP unwind the same way, as does Ctrl-Break on Windows,
with 149).
"""

import argparse
import functools
import os
import shlex
import statistics
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple, Protocol, TextIO

from rl_hardware.audio.arecord_microphone import (
    ArecordMicrophone,
    CaptureDevice,
    list_capture_devices,
)
from rl_hardware.audio.microphone import FRAME_SAMPLES, Microphone, MicrophoneError
from rl_hardware.audio.virtual_microphone import NoiseSource, VirtualMicrophone
from rl_hardware.audio.wav import WavPath, play_wav, read_wav
from rl_hardware.cli_args import INTERRUPTED, POSITIVE, bounded
from rl_hardware.drive import DifferentialDrive
from rl_hardware.drive_config import NS_PER_MS, DriveConfig, load_drive_config
from rl_hardware.fake_gpio import VirtualClock
from rl_hardware.fake_motors import FakeMotorBoard
from rl_hardware.gpio import Clock
from rl_hardware.linux_gpio import MOTOR_SIGNALS, MonotonicClock, exit_on_signals
from rl_hardware.motors import MotorBoard
from rl_hardware.voice.dispatcher import VoiceDispatcher, VoiceEvent, VoiceSettings, listen
from rl_hardware.voice.intents import STOP_WORDS, Intent, Lights, Move, Resume, Stop, parse_intent
from rl_hardware.voice.speech import SpeechRecognizer, Transcript
from rl_hardware.voice.vosk_recognizer import open_vosk

if TYPE_CHECKING:  # a dry run never loads it
    from rl_hardware.motor_guardian import Guardian

#: Silence after each clip, so the recogniser's endpoint (0.7 to 1.0 s after speech) can fire.
PAD_NS = 1_500_000_000
#: The environment variable naming the speech model's directory.
MODEL_ENV = "RL_VOSK_MODEL"
#: The least time between two lines of the board's duties while they change.
DUTY_LINE_NS = 250_000_000

#: The drive's watchdog under ``--drive``, in ms: no shorter than the loop's longest gap between two
#: sends of a command with a margin (57 ms measured on the Jetson under load, with synthetic clips), no
#: longer than a little over the lag at which the loop itself halts (250 ms).
WATCHDOG_MS = (100, 300)
#: The longest control period under ``--drive``, in ms: the watchdog acts on a tick.
MAX_PERIOD_MS = 50

_NS_PER_S = 1_000_000_000


class ClipRecognizer(SpeechRecognizer, Protocol):
    """A recogniser that can end the utterance in progress at the end of a clip:
    :class:`~rl_hardware.voice.vosk_recognizer.VoskRecognizer` is one."""

    def finish(self) -> list[Transcript]: ...


#: Opens the recogniser from the model's directory and the settings (:func:`open_vosk`).
OpenRecognizer = Callable[[Path, VoiceSettings], ClipRecognizer]
#: Opens the board ``listen --drive`` drives, for a ``with`` block, from the drive settings and the clock.
OpenBoard = Callable[[DriveConfig, Clock], AbstractContextManager[MotorBoard]]
#: Starts the process that stops that board's motors if this one dies, for a ``with`` block.
OpenGuardian = Callable[[DriveConfig], AbstractContextManager["Guardian"]]
#: Opens the microphone ``listen`` reads, from the parsed arguments and the clock.
OpenMicrophone = Callable[[argparse.Namespace, Clock], Microphone]
#: Starts the drive ticking and returns whether it still ticks: by default its own control thread
#: (:func:`start_thread`); a test may tick it on a virtual clock instead, as the virtual robot does.
StartDrive = Callable[[DifferentialDrive], Callable[[], bool]]


def start_thread(drive: DifferentialDrive) -> Callable[[], bool]:
    """Start the drive's control thread; it ticks until a motor write fails or the drive closes."""
    drive.start()
    return lambda: drive.running


class ClipRun(NamedTuple):
    """A clip through the recogniser: its transcripts, the audio's length (pad included) and the wall
    time the recogniser took."""

    transcripts: list[Transcript]
    audio_ns: int
    busy_ns: int


def describe(intent: Intent | None) -> str:
    """An intent in a few words: ``move forward``, ``lights on``, ``stop``, ``nothing``."""
    match intent:
        case None:
            return "nothing"
        case Move(direction=direction):
            return f"move {direction.value}"
        case Lights(on=on):
            return "lights on" if on else "lights off"
        case Resume():
            return "resume"
        case Stop():
            return "stop"


def expected_intent(path: Path, settings: VoiceSettings) -> tuple[bool, Intent | None]:
    """Whether ``path`` is scored, and the intent its name spells: ``robot_forward__03.wav`` expects
    what "robot forward" means with ``settings``, ``unknown__01.wav`` (or any phrase that is no
    command) nothing. A name without ``__`` is not scored."""
    phrase, scored, _ = path.stem.partition("__")
    if not scored:
        return False, None
    return True, parse_intent(phrase.replace("_", " "), settings.wake_word, settings.stop_words)


def transcribe_clip(
    recognizer: ClipRecognizer,
    path: WavPath,
    *,
    noise: WavPath | None = None,
    noise_source: NoiseSource | None = None,
) -> ClipRun:
    """``path`` (and ``noise``, a recording mixed in from the clip's start, or ``noise_source``,
    added to every frame) through a virtual microphone and ``recognizer``, reset first, then
    :data:`PAD_NS` of silence and the recogniser's :meth:`~ClipRecognizer.finish`.

    Raises:
        ValueError: A file is not a 16-bit PCM WAV file.
        OSError: A file cannot be read.
    """
    clock = VirtualClock()
    mic = VirtualMicrophone(clock, noise=noise_source)
    played = play_wav(mic, path)
    if noise is not None:
        play_wav(mic, noise)
    fmt = mic.format
    frames = -(-(played.size + fmt.sample_rate * PAD_NS // _NS_PER_S) // FRAME_SAMPLES)
    recognizer.reset()
    heard: list[Transcript] = []
    busy_ns = 0
    for _ in range(frames):
        frame = mic.read(FRAME_SAMPLES)
        started = time.perf_counter_ns()
        heard.extend(recognizer.accept(frame))
        busy_ns += time.perf_counter_ns() - started
    started = time.perf_counter_ns()
    heard.extend(recognizer.finish())
    busy_ns += time.perf_counter_ns() - started
    return ClipRun(heard, clock.now_ns(), busy_ns)


def _after_speech_ns(transcript: Transcript, now_ns: int) -> int | None:
    """How long after ``transcript``'s speech ended ``now_ns`` is; None when the end is unknown."""
    return None if transcript.speech_end_ns is None else now_ns - transcript.speech_end_ns


def _speech_delay(transcript: Transcript, now_ns: int) -> str:
    delay = _after_speech_ns(transcript, now_ns)
    return "" if delay is None else f"  {delay / _NS_PER_S:.2f} s after the speech ended"


def _transcript(transcript: Transcript) -> str:
    kind = "final  " if transcript.final else "partial"
    score = "" if transcript.confidence is None else f" conf {transcript.confidence:.2f}"
    return f'{kind} "{transcript.text}"{score}'


def _peak_memory_mb() -> float | None:
    try:
        import resource  # Unix only
    except ImportError:
        return None
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # KiB on Linux


class _Score:
    """The summary of ``transcribe``."""

    def __init__(self) -> None:
        self.commands = self.recognised = self.false_accepts = self.false_stops = 0
        self.unscored = self.unscored_stops = 0
        self.delays_s: list[float] = []
        self.audio_ns = self.busy_ns = 0

    def add(
        self, run: ClipRun, scored: bool, expected: Intent | None, settings: VoiceSettings
    ) -> str:
        self.audio_ns += run.audio_ns
        self.busy_ns += run.busy_ns
        acted = [settings.intent_of(t) for t in run.transcripts]
        intents = {intent for intent in acted if intent is not None}
        heard_stop = Stop() in intents
        if not scored:
            self.unscored += 1
            self.unscored_stops += heard_stop
            return "not scored"
        if heard_stop and expected != Stop():
            self.false_stops += 1
        if intents - {expected, Stop()}:
            self.false_accepts += 1
        if expected is None:
            return "false accept" if intents - {Stop()} else "no command, as expected"
        self.commands += 1
        if expected not in intents:
            return "not recognised"
        self.recognised += 1
        delays = [
            delay
            for t, intent in zip(run.transcripts, acted, strict=True)
            if intent == expected
            and t.final
            and (delay := _after_speech_ns(t, t.timestamp_ns)) is not None
        ]
        if delays:
            self.delays_s.append(delays[0] / _NS_PER_S)
        return "recognised"

    def lines(self) -> list[str]:
        lines = []
        if self.commands:
            share = 100 * self.recognised / self.commands
            lines.append(
                f"Commands recognised: {self.recognised} of {self.commands} ({share:.0f} %)"
            )
        lines.append(f"False accepts: {self.false_accepts} (a command acted on that was not said)")
        lines.append(f"Stops heard where none was said: {self.false_stops}")
        if self.unscored:
            lines.append(f"Not scored (no __ in the name): {self.unscored}")
            lines.append(f"Stops heard in unscored clips: {self.unscored_stops}")
        if self.delays_s:
            lines.append(
                f"Speech end to final: median {statistics.median(self.delays_s):.2f} s, "
                f"max {max(self.delays_s):.2f} s ({len(self.delays_s)} clips)"
            )
        audio_s, busy_s = self.audio_ns / _NS_PER_S, self.busy_ns / _NS_PER_S
        decoding = f"Decoding: {audio_s:.1f} s of audio in {busy_s:.2f} s"
        if audio_s:
            decoding += f" (real-time factor {busy_s / audio_s:.3f})"
        memory = _peak_memory_mb()
        if memory is not None:
            decoding += f"; peak memory {memory:.0f} MB"
        lines.append(decoding)
        return lines


def _transcribe(
    args: argparse.Namespace,
    settings: VoiceSettings,
    open_recognizer: OpenRecognizer,
    out: TextIO,
) -> int:
    recognizer = open_recognizer(args.model, settings)
    score = _Score()
    for path in args.clips:
        scored, expected = expected_intent(path, settings)
        run = transcribe_clip(recognizer, path, noise=args.noise)
        expects = f"expects {describe(expected)}" if scored else "not scored"
        print(f"{path.name} ({expects})", file=out)
        for transcript in run.transcripts:
            acted = describe(settings.intent_of(transcript))
            delay = _speech_delay(transcript, transcript.timestamp_ns)
            line = f"  {transcript.timestamp_ns / _NS_PER_S:6.2f} s  {_transcript(transcript)}"
            print(f"{line}  -> {acted}{delay}", file=out)
        verdict = score.add(run, scored, expected, settings)
        print(f"  {verdict}", file=out)
    print(file=out)
    for line in score.lines():
        print(line, file=out)
    return 0


def _playlist_ns(paths: Sequence[Path]) -> int:
    """How long ``--wav``'s clips play, each followed by :data:`PAD_NS` of silence."""
    total = 0
    for path in paths:
        clip, rate = read_wav(path)
        total += clip.size * _NS_PER_S // rate + PAD_NS
    return total


def open_microphone(args: argparse.Namespace, clock: Clock) -> Microphone:
    """``listen``'s microphone: the clips of ``--wav`` played on a virtual microphone in time on
    ``clock``, each followed by :data:`PAD_NS` of silence; otherwise arecord on ``--device``."""
    if not args.wav:
        return ArecordMicrophone(args.device, clock=clock)
    mic = VirtualMicrophone(clock)
    at = clock.now_ns()
    for path in args.wav:
        played = play_wav(mic, path, at)
        at += mic.format.ns_at(played.size) + PAD_NS
    return mic


class StandInLight:
    """The dry run's light: it only remembers whether it is on, for the printed state
    (a :class:`~rl_hardware.voice.dispatcher.LightsLike`)."""

    def __init__(self) -> None:
        self.lit = False

    def on(self) -> None:
        self.lit = True

    def off(self) -> None:
        self.lit = False


def _event_line(event: VoiceEvent, start_ns: int, duties: str) -> str:
    line = (
        f"{(event.time_ns - start_ns) / _NS_PER_S:7.2f} s  {event.action.value:<9} {event.reason}"
    )
    if event.transcript is not None:
        line += f'  ("{event.transcript.text}"'
        if event.transcript.confidence is not None:
            line += f" conf {event.transcript.confidence:.2f}"
        line += f"){_speech_delay(event.transcript, event.time_ns)}"
    return f"{line}  | {duties}"


def open_board(config: DriveConfig, clock: Clock) -> AbstractContextManager[MotorBoard]:
    """The real board of ``listen --drive``: the MOTORplate on this Jetson's header. Imported here, so
    that a dry run never loads what could reach a motor."""
    from rl_hardware import orin_nano_motorplate

    return orin_nano_motorplate.open_motorplate(
        clock, address=config.address, consumer="rl-hardware-voice"
    )


def open_guardian(config: DriveConfig) -> AbstractContextManager["Guardian"]:
    """The guardian of ``listen --drive``: a child process that stops the plate's motors if this one dies
    or freezes. Imported here, as :func:`open_board`'s module is."""
    from rl_hardware import motor_guardian

    return motor_guardian.started(config.address)


@contextmanager
def _guarded_board(
    config: DriveConfig, clock: Clock, open_board: OpenBoard, open_guardian: OpenGuardian
) -> Iterator[MotorBoard]:
    """The board of ``--drive``, opened only once its guardian is ready and closed before it ends."""
    from rl_hardware.motor_guardian import guarded

    with (
        open_guardian(config) as guardian,
        guarded(functools.partial(open_board, config, clock), guardian) as board,
    ):
        yield board


def weakens_a_stop(args: argparse.Namespace, settings: VoiceSettings) -> str | None:
    """Why ``listen --drive`` refuses these arguments and drive settings; None when it does not."""
    params = args.drive_config.params
    watchdog_ms, period_ms = params.watchdog_ns / NS_PER_MS, params.period_ns / NS_PER_MS
    low, high = WATCHDOG_MS
    if args.wav:
        return (
            "--drive listens to a microphone only, not --wav: a recording must not move the robot."
        )
    if settings.min_confidence < VoiceSettings.min_confidence:
        return f"--drive needs --min-confidence {VoiceSettings.min_confidence:g} or more."
    if "stop" not in settings.stop_words:
        return "--drive needs stop among the stop words: add --stop-word stop."
    if not low <= watchdog_ms <= high:
        return f"--drive needs [drive] watchdog_ms from {low} to {high}, not {watchdog_ms:g}."
    if period_ms > MAX_PERIOD_MS:
        return f"--drive needs [drive] period_ms of {MAX_PERIOD_MS} at most, not {period_ms:g}."
    return None


def _banner(args: argparse.Namespace, settings: VoiceSettings) -> str:
    if not args.drive:
        return (
            "DRY RUN: no motor is driven; the drive runs on a fake motor board and its duties are "
            "printed."
        )
    python = shlex.quote(sys.executable)  # the shell's own python may have no rl_hardware
    stop = f"{python} -m rl_hardware.motorplate_cli stop --address {args.drive_config.address}"
    return (
        f'LIVE: the motors are driven. Halted: say "{settings.wake_word} resume" to start. Nothing '
        "senses obstacles: keep the motor supply's switch in reach.\n"
        "A second process stops the motors if this one dies or freezes. If this one will not end, cut the "
        f"supply, or: kill -9 {os.getpid()}\n"
        f"If a wheel still turns: {stop}"
    )


def _listen(
    args: argparse.Namespace,
    settings: VoiceSettings,
    open_recognizer: OpenRecognizer,
    open_mic: OpenMicrophone,
    open_board: OpenBoard,
    open_guardian: OpenGuardian,
    start_drive: StartDrive,
    clock: Clock | None,
    out: TextIO,
) -> int:
    config = args.drive_config
    seconds = args.seconds
    if seconds is None and args.wav:
        seconds = _playlist_ns(args.wav) / _NS_PER_S

    def say(line: str) -> None:
        print(line, file=out, flush=True)

    say(_banner(args, settings))
    recognizer = open_recognizer(args.model, settings)  # before the microphone: no backlog
    clock = clock or MonotonicClock()
    light = StandInLight()

    mic: Microphone | None = None
    with exit_on_signals(MOTOR_SIGNALS):  # before the board opens, until everything is closed
        try:
            with (
                _guarded_board(config, clock, open_board, open_guardian)
                if args.drive
                else FakeMotorBoard(clock) as board,
                DifferentialDrive.on_board(
                    board, config.left_channel, config.right_channel, clock, config.params
                ) as drive,
            ):

                def duties() -> str:
                    left, right = drive.duties
                    state = "on" if light.lit else "off"
                    return f"left {left:+.2f} right {right:+.2f}, light {state}"

                dispatcher = VoiceDispatcher(drive, clock, settings, lights=light)
                if args.drive:
                    dispatcher.halt("not started")  # voice's own halt: a resume releases it
                ticking = start_drive(drive)
                mic = open_mic(args, clock)
                source = ", ".join(path.name for path in args.wav) if args.wav else args.device
                say(f"listening on {source}; Ctrl-C ends")
                start = clock.now_ns()
                deadline = None if seconds is None else start + round(seconds * _NS_PER_S)
                shown, last_duties, last_duty_ns = len(dispatcher.events), duties(), start
                # A drive whose control thread died (a motor write failed) takes commands and
                # drives nothing, with no watchdog: leaving the block raises what ended it.
                while ticking() and (deadline is None or clock.now_ns() < deadline):
                    try:
                        frame = listen(mic, recognizer, dispatcher)
                    finally:
                        for event in dispatcher.events[shown:]:
                            last_duties = duties()  # shown on the event's line
                            say(_event_line(event, start, last_duties))
                        shown = len(dispatcher.events)
                    now, current = clock.now_ns(), duties()
                    if current != last_duties and (
                        now - last_duty_ns >= DUTY_LINE_NS or drive.duties == (0.0, 0.0)
                    ):
                        say(f"{(now - start) / _NS_PER_S:7.2f} s  duties    {current}")
                        last_duties, last_duty_ns = current, now
                    # listen has halted. A new arecord gives fresh capture times; clips played
                    # again from the start would not, so --wav keeps its microphone.
                    if frame.dropped and not args.wav:
                        mic.close()
                        mic = open_mic(args, clock)
                        recognizer.reset()
                        say(
                            f"{(clock.now_ns() - start) / _NS_PER_S:7.2f} s  microphone reopened"
                            f"  | {duties()}"
                        )
        finally:  # after the motors have stopped: closing arecord can take 2.5 s
            if mic is not None:
                mic.close()
    return 0


def _stop_words(words: list[str] | None) -> frozenset[str]:
    return STOP_WORDS if not words else frozenset(words)


def parser() -> argparse.ArgumentParser:
    """The command line."""
    top = argparse.ArgumentParser(
        prog="python -m rl_hardware.voice",
        description="Microphones, recorded clips through the speech model, and voice commands, as a "
        "dry run or on the real motors.",
    )
    commands = top.add_subparsers(dest="command", required=True)
    commands.add_parser("devices", help="the capture devices, by their plughw names")
    transcribe = commands.add_parser("transcribe", help="WAV clips through the speech model")
    transcribe.add_argument("clips", nargs="+", type=Path, metavar="CLIP.wav")
    transcribe.add_argument(
        "--noise", type=Path, metavar="NOISE.wav", help="a recording mixed into every clip"
    )
    hear = commands.add_parser(
        "listen",
        help="voice commands on a fake motor board (a dry run), or with --drive the real one",
    )
    hear.add_argument(
        "--drive-config",
        required=True,
        type=Path,
        metavar="ROBOT.toml",
        help="the robot's drive settings (rl_hardware.drive_config); required: no defaults",
    )
    source = hear.add_mutually_exclusive_group()
    source.add_argument("--device", default="default", help="the ALSA device (default: default)")
    source.add_argument(
        "--wav", nargs="+", type=Path, metavar="CLIP.wav", help="play clips instead, in real time"
    )
    hear.add_argument(
        "--seconds",
        type=POSITIVE,
        help="stop after this long (default: until Ctrl-C, or the clips)",
    )
    hear.add_argument(
        "--drive",
        action="store_true",
        help="drive the real motors (the MOTORplate on this Jetson's header); starts halted",
    )
    for command in (transcribe, hear):
        command.add_argument(
            "--model",
            type=Path,
            default=os.environ.get(MODEL_ENV),
            help=f"the Vosk model's directory (default: ${MODEL_ENV})",
        )
        command.add_argument("--wake-word", default=VoiceSettings.wake_word)
        command.add_argument(
            "--stop-word",
            action="append",
            metavar="WORD",
            help=f"a stop word, repeated for several (default: {' '.join(sorted(STOP_WORDS))})",
        )
        command.add_argument(
            "--min-confidence",
            type=bounded(0, 1, "between 0 and 1", inclusive=True),
            default=VoiceSettings.min_confidence,
        )
    return top


def main(
    argv: list[str] | None = None,
    *,
    open_recognizer: OpenRecognizer = open_vosk,
    open_microphone: OpenMicrophone = open_microphone,
    open_board: OpenBoard = open_board,
    open_guardian: OpenGuardian = open_guardian,
    start_drive: StartDrive = start_thread,
    list_devices: Callable[[], list[CaptureDevice]] = list_capture_devices,
    clock: Clock | None = None,
    out: TextIO | None = None,
    err: TextIO | None = None,
) -> int:
    """Run the tool; returns the exit status. The keyword arguments let a test give it fakes: the
    recogniser, the microphone, the board of ``--drive`` and its guardian, how the drive ticks, the device list
    and the clock (default: the monotonic clock)."""
    out = out or sys.stdout
    err = err or sys.stderr
    commands = parser()
    args = commands.parse_args(argv)
    try:
        if args.command == "devices":
            devices = list_devices()
            for device in devices:
                print(f"{device.alsa_name}  {device.card_name} / {device.device_name}", file=out)
            if not devices:
                print("no capture device found", file=out)
            return 0
        if args.command == "listen":
            try:
                args.drive_config = load_drive_config(args.drive_config)
            except (ValueError, OSError) as error:
                commands.error(f"--drive-config: {error}")
        try:
            settings = VoiceSettings(
                wake_word=args.wake_word,
                stop_words=_stop_words(args.stop_word),
                min_confidence=args.min_confidence,
            )
        except ValueError as error:
            commands.error(str(error))
        if args.command == "listen" and args.drive:
            refusal = weakens_a_stop(args, settings)
            if refusal is not None:
                commands.error(refusal)
        if args.model is None:
            commands.error(f"name the speech model's directory with --model or ${MODEL_ENV}.")
        if args.command == "transcribe":
            return _transcribe(args, settings, open_recognizer, out)
        return _listen(
            args,
            settings,
            open_recognizer,
            open_microphone,
            open_board,
            open_guardian,
            start_drive,
            clock,
            out,
        )
    except KeyboardInterrupt:
        print("interrupted", file=err)
        return INTERRUPTED
    except (MicrophoneError, OSError, ValueError, ImportError, RuntimeError) as error:
        print(f"rl_hardware.voice: {error}", file=err)
        return 1
