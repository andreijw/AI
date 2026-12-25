"""The listen side of voice: frames in, events posted to the robot's loop, a stop that halts at once.

A :class:`VoiceListener` decides; the loop drives. For each transcript it applies voice's one rule
(:meth:`VoiceSettings.intent_of <rl_hardware.voice.settings.VoiceSettings.intent_of>`): a stop
word, in any transcript, partial or final, at any confidence, with or without the wake word, is a
stop; anything else needs a final, confident transcript and an exact phrase. On every stop word it
**posts** a :class:`~rl_hardware.voice.events.VoiceHalt` and **then** halts the drive itself, without
waiting for a tick: the runners read the latch before they drain the inbox, so the halt a step sees
always comes with its stop (the runtime's rule for a direct halt). It cannot know beforehand whether a
halt will set the latch, so it posts before every one. What that guarantees: the drive halts as soon
as the stop is heard, and no step sees the halt without its stop. It does not guarantee that nothing
lifts the halt: one that lands between a tick's drain and a resume decided on that tick (a keys Home
lifting the explorer's stop, say) is undone by that resume, and the next tick drains the stop and
halts again, so the drive runs for at most one tick more. A failure's halt undone so is not made
again: its fault asks for nothing (accepted, 2026-12-23).

**Its own failures are not stops** (the maintainer's decisions, 2026-12-23): lag, lost audio, an
error, a frame on another clock or no frame done for ``max_lag_ns`` (a deaf listener: a hung
recogniser or microphone) posts a :class:`~rl_hardware.voice.events.VoiceFault` each time, and only
the first of a run of them also halts the drive (posted first, as a stop is). The run of failures
ends, and voice counts as **recovered**, only after ``recover_ns`` (1 s) of frames heard whole and
in time, so a listener hovering at ``max_lag_ns`` halts once, not on every other frame. No source
asks for that halt, so the arbiter holds it as the drive's: the keys' Home lifts it and the keys
drive on while voice still fails, where a spoken stop holds as voice's. While the listener is
failing, a resume or a move it hears is posted with no intent (:data:`LISTENER_FAILING`), after the
frame's failure, so that nothing voice heard can lift the halt before voice has recovered; once it
has, voice's own "robot resume" lifts it, as the keys' Home does. A stop and the lights still count.

**The robot's own sounds are not commands** (the maintainer's decisions, 2026-12-25). Given
``own_sound``, what is heard as the robot sounds, or within the tail after it, is posted with no
intent (:data:`OWN_SOUND`): a move, a resume, the lights, a task or a phrase that is no command. **A
stop word always counts**, so a phrase of the robot's own that holds one halts it. The gate judges
when the words ended (:attr:`Transcript.speech_end_ns <rl_hardware.voice.speech.Transcript>`), not
when the recogniser returned them, up to a second later; with no speech end, when they were
returned. A robot passes ``own_sound=bundle.sound_log.covers``: without it nothing is gated.

Every other final transcript is posted as a :class:`~rl_hardware.voice.events.Heard`; the loop's
:class:`~rl_hardware.voice.source.VoiceSource` leases, resumes and lights. Its drive is a
:class:`~rl_hardware.motors.Halts`: halt only.

:func:`listen` is one frame: read it, check its clock, report lost audio as a failure, hand it to the
recogniser, report a failure when the listener is then more than ``max_lag_ns`` behind the frame's
end, act on each transcript, and post a :class:`~rl_hardware.voice.events.Listened`. An error is a
failure too, and is raised.

Where it runs:

- **On the robot**, on a thread of its own: :func:`start_listening`. The thread owns the microphone
  from then on, reopens it after lost audio when given ``reopen``, closes it when it ends, and posts
  its error as a :class:`~rl_hardware.voice.events.ListenFailed` before it ends; the run goes on for
  the other sources. A second thread, its watch, checks every ``watch_s`` that a frame was done
  within ``max_lag_ns`` (:meth:`VoiceListener.check_listening`), so a listener stuck in its
  recogniser or its microphone halts the drive once, whoever drives it. :meth:`Listening.stop` asks
  both to end and joins them with a timeout. A run with voice alone passes ``until=lambda: not
  listening.alive``; after the run, call :meth:`Listening.stop`, check :attr:`Listening.error`,
  and treat ``False`` as a thread still running with its microphone open.
- **On the virtual robot and in tests**, in the runner's wait, on the runner's thread: a thread
  cannot share a :class:`~rl_hardware.fake_gpio.VirtualClock`, and a microphone read sleeps it.
  :func:`listening_world` is a world for :func:`~rl_hardware.runtime.runner.run_virtual`, and
  :func:`listening_clock` a clock for :func:`~rl_hardware.runtime.runner.run_robot`. Both hear only
  the frames that end by the wait's deadline, then advance the rest, so the next tick runs on time
  and a step's ``dt`` stays a whole number of periods, even with a microphone started off the
  runner's grid; the next wait catches up from the microphone's buffer. Given ``reopen``,
  :func:`listening_clock` opens a new microphone after lost audio as the thread does, and the caller
  closes the microphones; :func:`listening_world` keeps its virtual microphone.

Standard library and :mod:`rl_hardware`'s portable modules only.
"""

import threading
from collections.abc import Callable, Iterable
from typing import Protocol

from rl_hardware.audio.microphone import FRAME_SAMPLES, AudioFrame, Microphone
from rl_hardware.gpio import Clock
from rl_hardware.motors import Halts
from rl_hardware.values import check_positive, check_positive_int
from rl_hardware.voice.events import Heard, Listened, ListenFailed, VoiceFault, VoiceHalt
from rl_hardware.voice.intents import MOVING_INTENTS, Stop
from rl_hardware.voice.settings import VoiceSettings
from rl_hardware.voice.speech import SpeechRecognizer, Transcript

#: The listener thread's name.
THREAD_NAME = "rl-hardware-voice"
#: The name of the thread that watches it for frames done.
WATCH_THREAD_NAME = "rl-hardware-voice-watch"
#: How long :meth:`Listening.stop` waits for the thread by default: a read returns within a frame
#: while the microphone runs, and an arecord read within its own 1 s timeout otherwise.
STOP_TIMEOUT_S = 2.0
#: How long the frames must be heard whole and in time after a failure before the next one halts
#: again, and before a resume or a move heard counts again: 50 frames of 20 ms.
RECOVER_NS = 1_000_000_000
#: How often the watch checks that a frame was done, in seconds.
WATCH_S = 0.05
#: Why a resume or a move heard while the listener is failing is posted with no intent.
LISTENER_FAILING = "heard while the listener is failing"
#: Why anything but a stop, heard as the robot sounds, is posted with no intent.
OWN_SOUND = "heard while the robot was playing a sound"
_NS_PER_S = 1_000_000_000


class VoiceListener:
    """Turns transcripts into events posted to the loop, and halts the drive on a stop and on the
    first of a run of failures.

    Its failures are reported from the listening thread and from the watch's, so what it keeps of
    them is behind a lock.

    Args:
        drive: What a stop halts, from the listener's thread: a
            :class:`~rl_hardware.drive.DifferentialDrive`, whose halt is thread-safe.
        clock: Times the events and the lag: the microphone's and the runner's clock.
        settings: The gate and the lag; the leases and speeds are the source's.
        post: Where the events go: the run's :meth:`Inbox.post
            <rl_hardware.runtime.contract.Inbox.post>`.
        recover_ns: How long the frames must be heard whole and in time, by their capture times,
            to end a run of failures.
        own_sound: Whether the robot was sounding at a time on ``clock``, asked from the listener's
            thread: ``own_sound=bundle.sound_log.covers``
            (:class:`~rl_hardware.audio.speaker.SoundLog`). None gates nothing, so a robot with a
            speaker that omits it acts on its own voice.

    Raises:
        ValueError: ``recover_ns`` is not a positive whole number.
    """

    def __init__(
        self,
        drive: Halts,
        clock: Clock,
        settings: VoiceSettings | None = None,
        *,
        post: Callable[[object], None],
        recover_ns: int = RECOVER_NS,
        own_sound: Callable[[int], bool] | None = None,
    ) -> None:
        check_positive_int("VoiceListener", "recover_ns", recover_ns)
        self._drive = drive
        self.clock = clock
        self.settings = VoiceSettings() if settings is None else settings
        self.post = post
        self._recover_ns = recover_ns
        self._own_sound = own_sound
        self._lock = threading.Lock()
        self._failing = False  # a failure halted the drive, and it has not recovered since
        self._in_time_from_ns: int | None = None  # the start of the frames in time since a failure
        self._done_ns = clock.now_ns()  # when the newest frame was done, or the watch started
        self._deaf = False  # failed for the silence since then

    @property
    def failing(self) -> bool:
        """Whether a run of failures has not ended: no ``recover_ns`` heard in time since."""
        with self._lock:
            return self._failing

    def halt(self, reason: str, transcript: Transcript | None = None) -> None:
        """Post a :class:`~rl_hardware.voice.events.VoiceHalt`, then halt the drive.

        Raises:
            Exception: The drive's halt failed (the stop is posted already).
        """
        self.post(VoiceHalt(self.clock.now_ns(), reason, transcript))
        self._drive.halt()  # after the post: the halt a tick sees comes with its stop

    def fail(self, reason: str) -> None:
        """Post a :class:`~rl_hardware.voice.events.VoiceFault`, and halt the drive if it is the
        first of a run of failures. Any failure starts the recovery again.

        Raises:
            Exception: The drive's halt failed (the failure is posted already).
        """
        with self._lock:
            halting = not self._failing
            self._failing = True
            self._in_time_from_ns = None
            self.post(VoiceFault(self.clock.now_ns(), reason, halting))
        if halting:
            self._drive.halt()  # after the post, as a stop's

    def hear(self, transcript: Transcript) -> None:
        """Act on ``transcript``: a stop halts (posted first); any other final one is posted as
        :class:`~rl_hardware.voice.events.Heard`, one that can set the robot moving (a resume, a
        move, a task: :data:`~rl_hardware.voice.intents.MOVING_INTENTS`) with no intent while the
        listener is failing; a partial one that is not a stop is dropped. A final one that is not
        a stop, heard as the robot sounded, is posted with no intent (:data:`OWN_SOUND`).

        Raises:
            Exception: The drive's halt failed.
        """
        intent = self.settings.intent_of(transcript)  # the one rule; below, only why not
        if isinstance(intent, Stop):
            self.halt("stop heard", transcript)
        elif transcript.final and self._heard_itself(transcript):
            self.post(Heard(self.clock.now_ns(), transcript, None, OWN_SOUND))
        elif isinstance(intent, MOVING_INTENTS):
            with self._lock:  # read and posted together, as fail() posts: no tick sees one between
                if self._failing:
                    self.post(Heard(self.clock.now_ns(), transcript, None, LISTENER_FAILING))
                else:
                    self.post(Heard(self.clock.now_ns(), transcript, intent))
        elif intent is not None:
            self.post(Heard(self.clock.now_ns(), transcript, intent))
        elif transcript.final:
            reason = "no command" if self.settings.confident(transcript) else "not confident enough"
            self.post(Heard(self.clock.now_ns(), transcript, None, reason))

    def _heard_itself(self, transcript: Transcript) -> bool:
        """Whether the robot was sounding when ``transcript``'s words ended."""
        if self._own_sound is None:
            return False
        said_ns = transcript.speech_end_ns
        return self._own_sound(transcript.timestamp_ns if said_ns is None else said_ns)

    def hear_frame(self, frame: AudioFrame, transcripts: Iterable[Transcript]) -> None:
        """A frame recognised: fail if the listener is more than ``max_lag_ns`` behind its end,
        hear its transcripts after that, then post :class:`~rl_hardware.voice.events.Listened`.

        A frame with no lost audio (``frame.dropped`` is the caller's failure) and in time counts
        towards the recovery: once the frames in time since the last failure span ``recover_ns``,
        the run of failures is over.

        Raises:
            Exception: The drive's halt failed.
        """
        now_ns = self.clock.now_ns()
        lag_ns = now_ns - frame.end_ns
        with self._lock:
            self._done_ns, self._deaf = now_ns, False
            in_time = lag_ns <= self.settings.max_lag_ns and not frame.dropped
            if in_time:
                if self._in_time_from_ns is None:
                    self._in_time_from_ns = frame.timestamp_ns
                if frame.end_ns - self._in_time_from_ns >= self._recover_ns:
                    self._failing = False
        if lag_ns > self.settings.max_lag_ns:  # before what was heard: it is not to be trusted
            self.fail(f"recognition {lag_ns / 1e6:.0f} ms behind the microphone")
        for transcript in transcripts:
            self.hear(transcript)
        self.post(Listened(frame.end_ns))

    def watch_from_now(self) -> None:
        """Count the silence :meth:`check_listening` looks for from now (the watch starting)."""
        with self._lock:
            self._done_ns, self._deaf = self.clock.now_ns(), False

    def check_listening(self) -> None:
        """Fail, once for a silence, when no frame was done for more than ``max_lag_ns``: a deaf
        listener, its recogniser or its microphone hung (the watch's check).

        Raises:
            Exception: The drive's halt failed.
        """
        with self._lock:
            silent_ns = self.clock.now_ns() - self._done_ns
            if self._deaf or silent_ns <= self.settings.max_lag_ns:
                return
            self._deaf = True
        self.fail(f"not listening: no frame in {silent_ns / 1e6:.0f} ms")


def listen(
    mic: Microphone,
    recognizer: SpeechRecognizer,
    listener: VoiceListener,
    samples: int = FRAME_SAMPLES,
) -> AudioFrame:
    """One frame: read it, recognise it, fail if audio was lost or behind, post what was heard.

    A frame timed on another clock than the listener's is refused, as its lag cannot be measured.
    Lost audio is a failure at once, before the frame is recognised. Then
    :meth:`VoiceListener.hear_frame` checks the lag, hears the transcripts after any failure, so a
    resume or a move heard in a failing frame is posted with no intent, and posts the frame as
    :class:`~rl_hardware.voice.events.Listened`.

    Returns:
        The frame read.

    Raises:
        BaseException: What the microphone, the recogniser or the drive raised, after it was
            posted as a failure (a failure of the halt itself is noted on it).
    """
    try:
        frame = mic.read(samples)
        clock = listener.clock
        if frame.clock_id != clock.clock_id:
            raise ValueError(
                f"The frame is timed on clock {frame.clock_id}, not the listener's "
                f"({clock.clock_id}): its lag cannot be checked."
            )
        if frame.dropped:
            listener.fail(f"audio lost: {frame.dropped} samples dropped")
        listener.hear_frame(frame, recognizer.accept(frame))
    except BaseException as error:
        try:
            listener.fail(f"error: {error!r}")
        except Exception as halt_error:  # the first error is the one to raise
            error.add_note(f"The drive's halt also failed: {halt_error!r}")
        raise
    return frame


def _next_microphone(
    frame: AudioFrame,
    mic: Microphone,
    recognizer: SpeechRecognizer,
    reopen: Callable[[], Microphone] | None,
) -> Microphone:
    """The microphone to read after ``frame``: after lost audio, a new one from ``reopen`` (the old
    one closed first, the recogniser reset), as a new capture gives fresh times; otherwise ``mic``.
    The listener has failed for the lost audio already.

    Raises:
        Exception: What ``reopen`` raised; the old microphone is closed.
    """
    if not frame.dropped or reopen is None:
        return mic
    mic.close()
    mic = reopen()
    recognizer.reset()
    return mic


class _Waits:
    """The one-thread wait: hear the frames that end by a deadline, then wait out the rest."""

    def __init__(
        self,
        clock: Clock,
        wait: Callable[[int], None],
        mic: Microphone,
        recognizer: SpeechRecognizer,
        listener: VoiceListener,
        samples: int,
        reopen: Callable[[], Microphone] | None,
    ) -> None:
        self._clock = clock
        self._wait = wait
        self._mic = mic
        self._recognizer = recognizer
        self._listener = listener
        self._samples = samples
        self._reopen = reopen
        # A frame's length, rounded up, so that a frame said to end by a deadline does.
        self._frame_ns = -(-samples * _NS_PER_S // mic.format.sample_rate)

    def wait(self, duration_ns: int) -> None:
        """Hear every frame that ends within ``duration_ns`` from now, then wait out the rest.

        The next frame starts at the latest now (a microphone is read no faster than it captures),
        so it ends by ``now + frame``: a frame is read while that is by the deadline. Frames already
        captured are read at once, so a wait that starts behind catches up. A slow recogniser may
        still end a frame's read past the deadline: the runner reports the overrun.
        """
        clock = self._clock
        deadline_ns = clock.now_ns() + duration_ns
        while clock.now_ns() + self._frame_ns <= deadline_ns:
            frame = listen(self._mic, self._recognizer, self._listener, self._samples)
            self._mic = _next_microphone(frame, self._mic, self._recognizer, self._reopen)
        rest_ns = deadline_ns - clock.now_ns()
        if rest_ns > 0:
            self._wait(rest_ns)


class _World(Protocol):
    """What :func:`~rl_hardware.runtime.runner.run_virtual` waits on (its ``VirtualWorld``, restated:
    importing the runtime loads NumPy)."""

    @property
    def clock(self) -> Clock: ...

    def advance(self, duration_ns: int) -> None: ...


class ListeningWorld:
    """A world whose advance listens first; see :func:`listening_world`."""

    def __init__(self, world: _World, waits: _Waits) -> None:
        self._world = world
        self._waits = waits

    @property
    def clock(self) -> Clock:
        """The world's clock."""
        return self._world.clock

    def advance(self, duration_ns: int) -> None:
        """Hear the frames that end within ``duration_ns``, then advance the world the rest."""
        self._waits.wait(duration_ns)


def listening_world(
    world: _World,
    mic: Microphone,
    recognizer: SpeechRecognizer,
    listener: VoiceListener,
    samples: int = FRAME_SAMPLES,
) -> ListeningWorld:
    """``world`` (the virtual robot) for :func:`~rl_hardware.runtime.runner.run_virtual`, listening
    in the runner's wait on its thread (see the module docstring), on the same microphone
    throughout."""
    return ListeningWorld(
        world, _Waits(world.clock, world.advance, mic, recognizer, listener, samples, None)
    )


class ListeningClock:
    """A clock whose sleep listens first; see :func:`listening_clock`."""

    def __init__(self, clock: Clock, waits: _Waits) -> None:
        self._clock = clock
        self._waits = waits

    @property
    def clock_id(self) -> str:
        """The wrapped clock's."""
        return self._clock.clock_id

    def now_ns(self) -> int:
        """The wrapped clock's time."""
        return self._clock.now_ns()

    def sleep_ns(self, duration_ns: int) -> None:
        """Hear the frames that end within ``duration_ns``, then sleep the rest."""
        self._waits.wait(duration_ns)


def listening_clock(
    clock: Clock,
    mic: Microphone,
    recognizer: SpeechRecognizer,
    listener: VoiceListener,
    samples: int = FRAME_SAMPLES,
    *,
    reopen: Callable[[], Microphone] | None = None,
) -> ListeningClock:
    """``clock`` for :func:`~rl_hardware.runtime.runner.run_robot` in tests, listening in the
    runner's wait on its thread (see the module docstring); ``reopen`` opens a new microphone after
    lost audio, None keeps the same one."""
    waits = _Waits(clock, clock.sleep_ns, mic, recognizer, listener, samples, reopen)
    return ListeningClock(clock, waits)


class Listening:
    """The listener's thread and its watch, started by :func:`start_listening`.

    A :class:`~rl_hardware.voice.events.ListenFailed` does not end the run: one with voice alone
    passes ``until=lambda: not listening.alive``. After the run, the caller calls :meth:`stop`,
    checks :attr:`error` (the thread's own, also posted as a ListenFailed, which a run that has
    ended no longer drains), and treats ``False`` from :meth:`stop` as a thread still running with
    its microphone open.
    """

    def __init__(
        self,
        mic: Microphone,
        recognizer: SpeechRecognizer,
        listener: VoiceListener,
        reopen: Callable[[], Microphone] | None,
        samples: int,
        watch_s: float = WATCH_S,
    ) -> None:
        check_positive("Listening", "watch_s", watch_s)
        self._mic = mic
        self._recognizer = recognizer
        self._listener = listener
        self._reopen = reopen
        self._samples = samples
        self._watch_s = watch_s
        self._stopping = threading.Event()
        self._ending = threading.Lock()
        self._thread = threading.Thread(target=self._run, name=THREAD_NAME, daemon=True)
        self._watcher = threading.Thread(target=self._watch, name=WATCH_THREAD_NAME, daemon=True)
        #: The first error, the thread's or a halt's that failed in the watch, also posted once as a
        #: ListenFailed; None while it runs, or when it was stopped.
        self.error: BaseException | None = None

    @property
    def alive(self) -> bool:
        """Whether the thread still runs."""
        return self._thread.is_alive()

    def _run(self) -> None:
        try:
            while not self._stopping.is_set():
                frame = listen(self._mic, self._recognizer, self._listener, self._samples)
                if not self._stopping.is_set():
                    self._mic = _next_microphone(frame, self._mic, self._recognizer, self._reopen)
        except BaseException as error:  # posted, and the thread ends
            self._failed(error)
        finally:
            self._mic.close()  # closing twice is harmless: the old one, if reopen failed

    def _watch(self) -> None:
        """Check every ``watch_s`` that a frame was done, until stopped (a thread that ended on an
        error stopped it too).

        A halt that fails in the check is posted as a ListenFailed, kept as :attr:`error`, and
        asks the thread to end after its frame.
        """
        try:
            while not self._stopping.wait(self._watch_s):
                self._listener.check_listening()
        except Exception as error:  # posted, and the listener ends
            self._failed(error)

    def _failed(self, error: BaseException) -> None:
        """Keep the first error, ask the thread to end, and post it once as a ListenFailed."""
        with self._ending:
            if self.error is not None:
                return
            self.error = error
        self._stopping.set()
        self._listener.post(ListenFailed(error))

    def start(self) -> None:
        """Start the thread and its watch, counting the silence from now (:func:`start_listening`
        does)."""
        self._listener.watch_from_now()
        self._thread.start()
        self._watcher.start()

    def stop(self, timeout_s: float = STOP_TIMEOUT_S) -> bool:
        """Ask the thread to end after its frame, and wait up to ``timeout_s`` for it; the watch
        ends within ``watch_s``.

        Returns:
            Whether the thread and its watch ended. One stuck inside the recogniser is left behind
            as a daemon thread, its microphone still open; a watch stuck in the drive's halt too.
        """
        self._stopping.set()
        self._thread.join(timeout_s)
        self._watcher.join(timeout_s)
        return not (self._thread.is_alive() or self._watcher.is_alive())


def start_listening(
    mic: Microphone,
    recognizer: SpeechRecognizer,
    listener: VoiceListener,
    *,
    reopen: Callable[[], Microphone] | None = None,
    samples: int = FRAME_SAMPLES,
    watch_s: float = WATCH_S,
) -> Listening:
    """Listen on a daemon thread of its own, which owns ``mic`` from now on, watched by another (see
    the module docstring).

    Open the first microphone before, on the calling thread, so a device that cannot be opened
    fails there.

    Args:
        mic: The open microphone; the thread closes it when it ends.
        recognizer: The speech recogniser, used by the thread only from now on.
        listener: Posts the events and halts the drive. On a robot with a speaker, make it with
            ``own_sound=bundle.sound_log.covers``, so that it ignores the robot's own sounds.
        reopen: Opens a new microphone after a frame with lost audio (the old one is closed first,
            and the recogniser reset); None keeps the same one.
        samples: Samples per frame.
        watch_s: How often the watch checks that a frame was done within ``max_lag_ns``.

    Returns:
        The running thread. A run with voice alone passes ``until=lambda: not listening.alive``, as
        the thread's error does not end the run. After the run, call its :meth:`~Listening.stop`,
        check its :attr:`~Listening.error`, and treat ``False`` as a thread still running with its
        microphone open.

    Raises:
        ValueError: ``watch_s`` is not a positive number.
    """
    listening = Listening(mic, recognizer, listener, reopen, samples, watch_s)
    listening.start()
    return listening
