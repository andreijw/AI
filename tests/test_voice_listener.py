"""rl_hardware.voice.listener: transcripts to events, a stop posted before its halt, the one-thread
waits and the listener's thread.

The frame step and the one-thread waits run on a VirtualClock, with the microphone double reading on
it. The thread's tests synchronise on the events it posts (a condition), never on sleeps; the one
end-to-end test runs the listener's thread beside :func:`run_robot` in real time, on a clock that
leaves out the pauses of a busy machine, with a real drive ticking on its own thread.
"""

import threading
import time

import pytest

from rl_hardware.audio.microphone import AudioFrame, MicrophoneError
from rl_hardware.audio.speaker import SoundLog
from rl_hardware.drive import DifferentialDrive, DriveParams
from rl_hardware.fake_gpio import VirtualClock
from rl_hardware.fake_motors import FakeMotorBoard
from rl_hardware.motors import Commands, DriveLike, Halts
from rl_hardware.runtime import (
    HardwareBundle,
    Inbox,
    Outputs,
    RunParams,
    Sensors,
    run_robot,
    run_virtual,
)
from rl_hardware.runtime.arbiter import DRIVE, ArbiterStep, Priority, decision_line
from rl_hardware.voice.events import Action, Heard, Listened, ListenFailed, VoiceFault, VoiceHalt
from rl_hardware.voice.fake_speech import ScriptedRecognizer
from rl_hardware.voice.intents import Direction, GoTo, Lights, Move, Resume, Stop
from rl_hardware.voice.listener import (
    LISTENER_FAILING,
    OWN_SOUND,
    RECOVER_NS,
    THREAD_NAME,
    WATCH_THREAD_NAME,
    VoiceListener,
    listen,
    listening_clock,
    listening_world,
    start_listening,
)
from rl_hardware.voice.settings import VoiceSettings
from rl_hardware.voice.source import VoiceSource
from rl_hardware.voice.speech import Transcript
from tests.runtime_helpers import ClockWorld, HungDrive, RecordingStep, SpyDrive, ticking_drive
from tests.test_voice_settings import INTENT_CASES
from tests.voice_doubles import ClockMicrophone, PauseSkippingClock

MS = 1_000_000
FRAME_NS = 20 * MS
SETTINGS = VoiceSettings()


class Posts:
    """The listener's ``post``: keeps what it is given, and lets a test wait for it."""

    def __init__(self):
        self.events = []
        self._changed = threading.Condition()

    def __call__(self, event):
        with self._changed:
            self.events.append(event)
            self._changed.notify_all()

    def of(self, kind):
        with self._changed:
            return [event for event in self.events if isinstance(event, kind)]

    def wait_for(self, predicate, timeout_s=5.0):
        with self._changed:
            assert self._changed.wait_for(lambda: predicate(self.events), timeout_s), self.events


class HaltingDrive(SpyDrive):
    """A spy drive that checks that a stop, or a failure the listener halts for, was posted before
    each halt."""

    def __init__(self, posts):
        super().__init__()
        self.posts = posts
        self.halts = 0
        self.posted_before = []

    def halt(self):
        self.halts += 1
        halting = self.posts.of(VoiceHalt) + [f for f in self.posts.of(VoiceFault) if f.halted]
        self.posted_before.append(len(halting) == self.halts)
        return super().halt()


def make_listener(clock, **settings):
    posts = Posts()
    drive = HaltingDrive(posts)
    return VoiceListener(drive, clock, VoiceSettings(**settings), post=posts), posts, drive


def text(words, confidence=0.9, final=True, at=0):
    return Transcript(words, confidence, final, at)


# --- Rule 1: a stop is believed, a move must convince ------------------------------------------


@pytest.mark.parametrize(
    "transcript",
    [
        text("stop", confidence=0.1, final=False),
        text("halt now please", confidence=None),
        text("robot freeze"),
    ],
    ids=["partial and unsure", "unscored, no wake word", "with the wake word"],
)
def test_a_stop_word_anywhere_posts_a_stop_then_halts(transcript):
    listener, posts, drive = make_listener(VirtualClock())
    listener.hear(transcript)
    assert posts.events == [VoiceHalt(0, "stop heard", transcript)], "once, never also as Heard"
    assert drive.halts == 1


def test_every_halt_comes_after_its_stop_is_posted():
    clock = VirtualClock()
    listener, posts, drive = make_listener(clock)
    listener.hear(text("stop"))
    listener.hear(text("stop"))
    listener.halt("audio lost: 320 samples dropped")
    assert drive.posted_before == [True, True, True], "posted first, before every halt"


def test_a_confident_command_is_posted_as_heard_with_its_intent():
    listener, posts, drive = make_listener(VirtualClock())
    listener.hear(text("robot forward"))
    assert posts.events == [Heard(0, text("robot forward"), Move(Direction.FORWARD))]
    assert drive.halts == 0


@pytest.mark.parametrize(
    ("transcript", "reason"),
    [
        (text("robot forward", confidence=0.4), "not confident enough"),
        (text("robot forward", confidence=None), "not confident enough"),
        (text("forward"), "no command"),
        (text("robot dance"), "no command"),
    ],
)
def test_a_final_transcript_with_no_command_is_posted_with_why_not(transcript, reason):
    listener, posts, _ = make_listener(VirtualClock())
    listener.hear(transcript)
    assert posts.events == [Heard(0, transcript, None, reason)]


def test_a_partial_transcript_that_is_no_stop_is_dropped():
    listener, posts, _ = make_listener(VirtualClock())
    listener.hear(text("robot forward", final=False))
    assert posts.events == []


@pytest.mark.parametrize("confidence", [0.01, 0.0, None])
@pytest.mark.parametrize("final", [False, True])
@pytest.mark.parametrize("words", ["stop", "uh freeze", "robot forward stop", "HALT!"])
def test_a_stop_at_any_confidence_partial_or_final_halts_a_driving_drive_at_once(
    confidence, final, words
):
    clock = VirtualClock()
    with ticking_drive(clock) as drive:
        drive.command(0.2, 0.0)
        clock.sleep_ns(100 * MS)
        assert drive.duties == (0.4, 0.4), "moving before the stop: 0.2 m/s of 0.5 m/s"
        posts = Posts()
        heard = Transcript(words, confidence, final, clock.now_ns())
        VoiceListener(drive, clock, post=posts).hear(heard)
        assert drive.halted, f"{words!r} (confidence {confidence}, final {final}) should halt"
        assert drive.duties == (0.0, 0.0), "both motors zeroed at once, not on the next tick"
    assert posts.events == [VoiceHalt(100 * MS, "stop heard", heard)]


def test_a_drive_is_what_the_listener_halts_and_the_runner_commands():
    with ticking_drive(VirtualClock()) as drive:
        assert isinstance(drive, Halts) and isinstance(drive, Commands)
        assert isinstance(drive, DriveLike)


@pytest.mark.parametrize(
    "words, confidence, final, why",
    [
        ("robot forward", 0.59, True, "below the confidence threshold"),
        ("robot forward", None, True, "unscored, and allow_unscored is off"),
        ("robot forward", 0.95, False, "a partial transcript"),
        ("forward", 0.95, True, "no wake word"),
        ("robot forward two metres", 0.95, True, "extra words"),
        ("robot dance", 0.95, True, "unknown speech"),
        ("robot go", 0.95, True, "'go' is not a command"),
    ],
)
def test_a_command_that_fails_the_gate_is_no_move(words, confidence, final, why):
    listener, posts, drive = make_listener(VirtualClock())
    listener.hear(text(words, confidence, final))
    assert [e.intent for e in posts.of(Heard) if e.intent is not None] == [], why
    assert drive.halts == 0


@pytest.mark.parametrize(
    "confidence, settings",
    [(0.6, {}), (None, {"allow_unscored": True}), (0.3, {"min_confidence": 0.25})],
)
def test_a_command_that_passes_the_gate_is_posted_as_a_move(confidence, settings):
    listener, posts, _ = make_listener(VirtualClock(), **settings)
    listener.hear(text("robot forward", confidence))
    assert posts.events == [Heard(0, text("robot forward", confidence), Move(Direction.FORWARD))]


def test_another_wake_word_is_honoured():
    listener, posts, _ = make_listener(VirtualClock(), wake_word="computer")
    listener.hear(text("robot forward"))
    listener.hear(text("computer forward"))
    assert [event.intent for event in posts.events] == [None, Move(Direction.FORWARD)]


def test_configured_stop_words_halt_and_the_default_ones_do_not():
    listener, posts, drive = make_listener(VirtualClock(), stop_words=frozenset({"whoa"}))
    listener.hear(text("stop", confidence=0.99))
    listener.hear(text("whoa", confidence=None, final=False))
    assert [type(event) for event in posts.events] == [Heard, VoiceHalt]
    assert posts.events[0].reason == "no command", "'stop' is no stop word here"
    assert drive.halts == 1


@pytest.mark.parametrize("transcript, intent", INTENT_CASES)
def test_the_listener_acts_on_what_the_settings_say(transcript, intent):
    """One rule: the listener posts exactly ``intent_of``'s answer, a stop as a VoiceHalt."""
    listener, posts, drive = make_listener(VirtualClock())
    listener.hear(transcript)
    acted = [getattr(event, "intent", Stop()) for event in posts.events]
    assert [i for i in acted if i is not None] == ([] if intent is None else [intent])
    assert drive.halts == (intent == Stop())


def test_events_carry_the_listeners_time():
    clock = VirtualClock()
    clock.sleep_ns(1234 * MS)
    listener, posts, _ = make_listener(clock)
    listener.hear(text("robot resume", at=1000 * MS))
    listener.hear(text("stop", at=1000 * MS))
    assert [event.time_ns for event in posts.events] == [1234 * MS, 1234 * MS]


# --- The frame step ------------------------------------------------------------------------------


def frames_on(clock, script=(), delay_ns=0):
    """A silent microphone on ``clock`` and a recogniser of ``script`` that takes ``delay_ns`` on it
    per frame."""
    return ClockMicrophone(clock), ScriptedRecognizer(script, clock=clock, delay_ns=delay_ns)


def test_each_frame_is_posted_as_listened_after_what_was_heard_in_it():
    clock = VirtualClock()
    listener, posts, _ = make_listener(clock)
    mic, recognizer = frames_on(clock, [text("robot resume", at=30 * MS)])
    for _ in range(2):
        listen(mic, recognizer, listener)
    assert posts.events == [
        Listened(20 * MS),
        Heard(40 * MS, text("robot resume", at=30 * MS), Resume()),
        Listened(40 * MS),
    ]


def test_a_listener_behind_the_microphone_halts_as_a_failure():
    clock = VirtualClock()
    listener, posts, drive = make_listener(clock)
    mic, recognizer = frames_on(clock, delay_ns=300 * MS)
    listen(mic, recognizer, listener)
    assert posts.events == [
        VoiceFault(320 * MS, "recognition 300 ms behind the microphone", halted=True),
        Listened(20 * MS),
    ]
    assert drive.posted_before == [True]


def test_lost_audio_fails_before_the_frame_is_recognised_and_a_resume_in_it_has_no_intent():
    clock = VirtualClock()
    listener, posts, drive = make_listener(clock)
    resume = text("robot resume", at=10 * MS)
    mic, recognizer = frames_on(clock, [resume])
    mic.lose(320)  # 20 ms lost: the frame ends at 40 ms
    listen(mic, recognizer, listener)
    assert posts.events == [
        VoiceFault(40 * MS, "audio lost: 320 samples dropped", halted=True),
        Heard(40 * MS, resume, None, LISTENER_FAILING),
        Listened(40 * MS),
    ], "one failure a frame, posted before what was heard in it"
    assert drive.posted_before == [True]


@pytest.mark.parametrize(
    "transcript",
    [text("robot resume"), text("robot forward"), text("robot turn left")],
    ids=["resume", "forward", "turn"],
)
def test_a_resume_or_a_move_heard_in_a_frame_behind_is_posted_after_the_failure_with_no_intent(
    transcript,
):
    clock = VirtualClock()
    listener, posts, _ = make_listener(clock)
    mic, recognizer = frames_on(clock, [transcript], delay_ns=300 * MS)
    listen(mic, recognizer, listener)
    assert posts.events == [
        VoiceFault(320 * MS, "recognition 300 ms behind the microphone", halted=True),
        Heard(320 * MS, transcript, None, LISTENER_FAILING),
        Listened(20 * MS),
    ]


@pytest.mark.parametrize("words", ["robot go home", "robot go to dock", "robot explore"])
def test_a_task_heard_in_a_frame_behind_is_posted_with_no_intent_as_a_move_is(words):
    """A task sets the robot moving too: a failing listener's is not to be trusted."""
    clock = VirtualClock()
    listener, posts, _ = make_listener(clock, places=frozenset({"dock"}))
    transcript = text(words)
    mic, recognizer = frames_on(clock, [transcript], delay_ns=300 * MS)
    listen(mic, recognizer, listener)
    assert posts.events[1] == Heard(320 * MS, transcript, None, LISTENER_FAILING)


def test_a_task_heard_in_time_is_posted_with_its_intent():
    clock = VirtualClock()
    listener, posts, _ = make_listener(clock, places=frozenset({"dock"}))
    listener.hear(text("robot go to dock"))
    assert posts.events == [Heard(0, text("robot go to dock"), GoTo("dock"))]


def test_lights_and_a_stop_heard_in_a_frame_behind_still_count():
    clock = VirtualClock()
    listener, posts, drive = make_listener(clock)
    lights, stop = text("robot lights on"), text("stop", confidence=0.2, final=False)
    mic, recognizer = frames_on(clock, [lights, stop], delay_ns=300 * MS)
    listen(mic, recognizer, listener)
    assert posts.events[1:3] == [
        Heard(320 * MS, lights, Lights(on=True)),
        VoiceHalt(320 * MS, "stop heard", stop),
    ]
    assert drive.halts == 2 and drive.posted_before == [True, True]


class Delays:
    """A recogniser that hears nothing and takes the next of ``delays_ns`` on ``clock`` per frame."""

    def __init__(self, clock, delays_ns):
        self.clock = clock
        self.delays_ns = list(delays_ns)

    def accept(self, frame):
        self.clock.sleep_ns(self.delays_ns.pop(0) if self.delays_ns else 0)
        return []

    def reset(self):
        pass


class Lags:
    """A recogniser that hears nothing and ends each frame's recognition the next of ``lags_ns``
    after the frame's end (0 once they run out), or at once when it is behind by more already."""

    def __init__(self, clock, lags_ns):
        self.clock = clock
        self.lags_ns = list(lags_ns)

    def accept(self, frame):
        lag_ns = self.lags_ns.pop(0) if self.lags_ns else 0
        self.clock.sleep_ns(max(0, frame.end_ns + lag_ns - self.clock.now_ns()))
        return []

    def reset(self):
        pass


@pytest.mark.parametrize(("extra_ns", "halts"), [(0, False), (1, True)], ids=["250 ms", "+1 ns"])
def test_a_lag_of_exactly_max_lag_is_within_it(extra_ns, halts):
    # The frame's recognition ends 250 ms (+ 1 ns) after the frame: that far behind the microphone.
    clock = VirtualClock()
    listener, posts, drive = make_listener(clock)
    listen(ClockMicrophone(clock), Lags(clock, [250 * MS + extra_ns]), listener)
    assert (drive.halts == 1) is halts, f"{250 * MS + extra_ns} ns behind: halted should be {halts}"
    assert len(posts.of(VoiceFault)) == int(halts)


def test_a_listener_hovering_at_max_lag_halts_once():
    # 260, 240, 260, 240 ms ... behind for 2 s (max_lag 250 ms): never 1 s heard in time.
    clock = VirtualClock()
    listener, posts, drive = make_listener(clock)
    mic = ClockMicrophone(clock)
    recognizer = Lags(clock, [260 * MS, 240 * MS] * 50)
    for _ in range(100):
        listen(mic, recognizer, listener)
    assert len(posts.of(VoiceFault)) == 50, "a failure every other frame"
    assert drive.halts == 1, "one halt for the whole run: a frame in time is no recovery"
    assert listener.failing


@pytest.mark.parametrize(("in_time", "halts"), [(49, 1), (50, 2)], ids=["0.98 s", "1 s"])
def test_a_failure_halts_again_only_after_recover_ns_of_frames_heard_whole_and_in_time(
    in_time, halts
):
    # 260 ms behind, then catching up 20 ms a frame (240 ms behind: in time) and keeping up, for
    # ``in_time`` frames of 20 ms, then 260 ms behind again.
    clock = VirtualClock()
    listener, posts, drive = make_listener(clock)
    mic = ClockMicrophone(clock)
    recognizer = Lags(clock, [260 * MS] + [0] * in_time + [260 * MS])
    for _ in range(in_time + 1):
        listen(mic, recognizer, listener)
    assert listener.failing is (in_time * FRAME_NS < RECOVER_NS), "recovered after 1 s"
    listen(mic, recognizer, listener)
    assert [f.halted for f in posts.of(VoiceFault)] == [True, halts == 2]
    assert drive.halts == halts and drive.posted_before == [True] * halts


def test_a_failure_in_the_recovery_starts_it_again():
    clock = VirtualClock()
    listener, posts, drive = make_listener(clock)
    mic = ClockMicrophone(clock)
    recognizer = Lags(clock, [260 * MS] + [0] * 30 + [260 * MS] + [0] * 30 + [260 * MS])
    for _ in range(63):
        listen(mic, recognizer, listener)
    assert drive.halts == 1, "1.2 s in time in all, never 1 s in a row"


def test_an_error_while_the_listener_fails_halts_no_more():
    clock = VirtualClock()
    listener, posts, drive = make_listener(clock)
    mic, recognizer = frames_on(clock, delay_ns=300 * MS)
    listen(mic, recognizer, listener)
    mic.close()
    with pytest.raises(MicrophoneError):
        listen(mic, recognizer, listener)
    assert [f.halted for f in posts.of(VoiceFault)] == [True, False]
    assert posts.of(VoiceFault)[1].reason.startswith("error: MicrophoneError")
    assert drive.halts == 1


@pytest.mark.parametrize("recover_ns", [0, -1, 1.5, True])
def test_a_recover_ns_that_is_not_a_positive_whole_number_is_refused(recover_ns):
    with pytest.raises(ValueError, match="recover_ns"):
        VoiceListener(SpyDrive(), VirtualClock(), post=Posts(), recover_ns=recover_ns)


# --- A deaf listener: no frame done within max_lag_ns ---------------------------------------------


def test_a_listener_with_no_frame_done_within_max_lag_fails_once_as_not_listening():
    clock = VirtualClock()
    listener, posts, drive = make_listener(clock)
    clock.sleep_ns(SETTINGS.max_lag_ns)
    listener.check_listening()
    assert posts.events == [], "max_lag_ns is not yet too long"
    clock.sleep_ns(1 * MS)
    listener.check_listening()
    assert posts.events == [VoiceFault(251 * MS, "not listening: no frame in 251 ms", halted=True)]
    for _ in range(20):
        clock.sleep_ns(50 * MS)
        listener.check_listening()
    assert len(posts.events) == 1 and drive.halts == 1, "once for a silence"
    assert drive.posted_before == [True]


def test_a_listener_deaf_again_before_it_recovered_fails_without_a_halt():
    clock = VirtualClock()
    listener, posts, drive = make_listener(clock)
    clock.sleep_ns(300 * MS)
    listener.check_listening()
    mic, recognizer = frames_on(clock)
    listen(mic, recognizer, listener)  # a frame done, in time
    clock.sleep_ns(300 * MS)
    listener.check_listening()
    assert [(f.reason, f.halted) for f in posts.of(VoiceFault)] == [
        ("not listening: no frame in 300 ms", True),
        ("not listening: no frame in 300 ms", False),
    ], "a frame done ends the silence, not the run of failures"
    assert drive.halts == 1


def test_watching_from_now_counts_the_silence_from_now():
    clock = VirtualClock()
    listener, posts, _ = make_listener(clock)
    clock.sleep_ns(1000 * MS)  # made long before it listens
    listener.watch_from_now()
    clock.sleep_ns(SETTINGS.max_lag_ns)
    listener.check_listening()
    assert posts.events == []


def test_a_spoken_stop_halts_even_while_the_listener_is_failing():
    clock = VirtualClock()
    listener, posts, drive = make_listener(clock)
    mic, recognizer = frames_on(clock, delay_ns=300 * MS)
    listen(mic, recognizer, listener)
    listener.hear(text("stop", confidence=0.2, final=False))
    assert [type(e) for e in posts.events] == [VoiceFault, Listened, VoiceHalt]
    assert drive.halts == 2 and drive.posted_before == [True, True]


def test_a_frame_timed_on_another_clock_is_refused_and_halts():
    listener, posts, drive = make_listener(VirtualClock())
    mic, recognizer = frames_on(VirtualClock())  # its own clock: another id
    with pytest.raises(ValueError, match="its lag cannot be checked"):
        listen(mic, recognizer, listener)
    assert [type(event) for event in posts.events] == [VoiceFault]
    assert posts.events[0].reason.startswith("error: ValueError")
    assert drive.posted_before == [True]


def test_an_error_whose_halt_fails_too_is_raised_with_the_halts_failure_noted():
    clock = VirtualClock()
    posts = Posts()
    listener = VoiceListener(HungDrive(), clock, post=posts)
    mic, recognizer = frames_on(clock)
    mic.close()
    with pytest.raises(MicrophoneError) as raised:
        listen(mic, recognizer, listener)
    assert any("halt also failed" in note for note in raised.value.__notes__)
    assert [type(event) for event in posts.events] == [VoiceFault], "posted before the halt failed"


def test_post_must_be_named():
    with pytest.raises(TypeError):
        VoiceListener(HaltingDrive(Posts()), VirtualClock(), VoiceSettings(), Posts())


# --- The one-thread waits ------------------------------------------------------------------------


def test_the_clock_wait_hears_only_frames_that_end_by_its_deadline_with_a_microphone_off_grid():
    clock = VirtualClock()
    clock.sleep_ns(7 * MS)  # the microphone starts off the runner's grid
    listener, posts, _ = make_listener(clock)
    mic, recognizer = frames_on(clock)
    waiting = listening_clock(clock, mic, recognizer, listener)
    assert (waiting.clock_id, waiting.now_ns()) == (clock.clock_id, 7 * MS)
    waiting.sleep_ns(93 * MS)
    assert clock.now_ns() == 100 * MS, "the deadline, not a frame past it"
    assert [frame.end_ns for frame in recognizer.frames] == [27 * MS, 47 * MS, 67 * MS, 87 * MS]
    waiting.sleep_ns(100 * MS)
    assert clock.now_ns() == 200 * MS
    assert [frame.end_ns for frame in recognizer.frames][4:] == [
        107 * MS,
        127 * MS,
        147 * MS,
        167 * MS,
        187 * MS,
    ], "the next wait goes on from the buffer"
    assert [event.end_ns for event in posts.of(Listened)][-1] == 187 * MS
    waiting.sleep_ns(20 * MS)
    assert recognizer.frames[-1].end_ns == 207 * MS, "a frame that ends on the deadline is heard"
    assert clock.now_ns() == 220 * MS


class Resets(ScriptedRecognizer):
    """A scripted recogniser that counts its resets."""

    resets = 0

    def reset(self):
        self.resets += 1
        super().reset()


@pytest.mark.parametrize("reopening", [True, False], ids=["reopen", "keep"])
def test_the_clock_wait_opens_a_new_microphone_after_lost_audio_when_given_reopen(reopening):
    clock = VirtualClock()
    listener, posts, _ = make_listener(clock)
    first, recognizer = ClockMicrophone(clock), Resets([])
    opened = []

    def reopen():
        opened.append(ClockMicrophone(clock))
        return opened[-1]

    waiting = listening_clock(
        clock, first, recognizer, listener, reopen=reopen if reopening else None
    )
    waiting.sleep_ns(40 * MS)
    first.lose(320)  # the next frame ends at 80 ms
    waiting.sleep_ns(60 * MS)
    assert posts.of(VoiceFault)[0].reason == "audio lost: 320 samples dropped"
    if reopening:
        assert first.closed and len(opened) == 1 and not opened[0].closed
        assert recognizer.resets == 1, "the cut utterance dropped"
        assert recognizer.frames[-1].timestamp_ns == 80 * MS, "the new one's first frame"
    else:
        assert not first.closed and recognizer.resets == 0
        assert recognizer.frames[-1].timestamp_ns == 80 * MS, "the same one, on from the gap"
    assert clock.now_ns() == 100 * MS


def test_a_wait_shorter_than_a_frame_hears_nothing_and_ends_on_time():
    clock = VirtualClock()
    listener, posts, _ = make_listener(clock)
    mic, recognizer = frames_on(clock)
    listening_clock(clock, mic, recognizer, listener).sleep_ns(19 * MS)
    assert recognizer.frames == [] and posts.events == []
    assert clock.now_ns() == 19 * MS


def test_run_virtual_on_a_listening_world_ticks_on_its_grid():
    world = ClockWorld()
    world.clock.sleep_ns(13 * MS)
    listener, _, _ = make_listener(world.clock)
    mic, recognizer = frames_on(world.clock)
    step = RecordingStep()
    period = 50 * MS
    run_virtual(
        step,
        HardwareBundle(drive=SpyDrive()),
        listening_world(world, mic, recognizer, listener),
        RunParams(period_ns=period),
        max_ns=10 * period,
    )
    assert step.times == [13 * MS + k * period for k in range(10)], "a whole number of periods"
    ends = [frame.end_ns for frame in recognizer.frames]
    assert ends == [13 * MS + k * FRAME_NS for k in range(1, len(ends) + 1)], "none lost"


def test_run_robot_on_a_listening_clock_ticks_on_its_grid_and_the_step_sees_what_was_heard():
    clock = VirtualClock()
    inbox = Inbox()
    listener = VoiceListener(SpyDrive(), clock, post=inbox.post)
    mic, recognizer = frames_on(clock, [text("robot resume", at=150 * MS)])
    step = RecordingStep()
    run_robot(
        step,
        HardwareBundle(drive=SpyDrive()),
        RunParams(period_ns=100 * MS),
        clock=listening_clock(clock, mic, recognizer, listener),
        inbox=inbox,
        max_ns=300 * MS,
    )
    assert step.times == [0, 100 * MS, 200 * MS]
    heard = [now for now, sensors in step.seen if any(isinstance(e, Heard) for e in sensors.events)]
    assert heard == [200 * MS]


def test_a_wait_running_late_on_a_slow_recogniser_hears_no_frame_once_past_its_deadline():
    clock = VirtualClock()
    listener, _, _ = make_listener(clock)
    mic, recognizer = frames_on(clock, delay_ns=30 * MS)
    listening_clock(clock, mic, recognizer, listener).sleep_ns(100 * MS)
    assert len(recognizer.frames) == 3
    assert clock.now_ns() == 110 * MS, "late: the runner reports the overrun"


def test_the_waits_post_to_the_run_so_the_next_tick_sees_what_was_heard():
    world = ClockWorld()
    inbox = Inbox()
    listener = VoiceListener(SpyDrive(), world.clock, post=inbox.post)
    mic, recognizer = frames_on(world.clock, [text("robot resume", at=150 * MS)])
    step = RecordingStep()
    run_virtual(
        step,
        HardwareBundle(drive=SpyDrive()),
        listening_world(world, mic, recognizer, listener),
        RunParams(period_ns=100 * MS),
        inbox=inbox,
        max_ns=300 * MS,
    )
    seen = {now: [type(e).__name__ for e in sensors.events] for now, sensors in step.seen}
    assert "Heard" in seen[200 * MS] and "Heard" not in seen[100 * MS]


class BrokenMicrophoneError(MicrophoneError):
    pass


@pytest.mark.parametrize("runner", ["virtual", "robot"])
def test_a_failed_listener_does_not_end_the_run_and_the_drive_ends_halted(runner):
    # The listener's thread halted the drive (a failure) and posted its error; the run goes on for
    # the other sources, and the caller reads the error from Listening.error.
    error = BrokenMicrophoneError("the device went away")
    world = ClockWorld()
    inbox = Inbox()
    inbox.post(ListenFailed(error))
    drive = SpyDrive()
    source = VoiceSource()
    step = ArbiterStep({"voice": (Priority.USER, source)})
    params = RunParams(period_ns=50 * MS)
    if runner == "virtual":
        run_virtual(step, HardwareBundle(drive=drive), world, params, inbox=inbox, max_ns=200 * MS)
    else:
        bundle = HardwareBundle(drive=drive)
        run_robot(step, bundle, params, clock=world.clock, inbox=inbox, max_ns=200 * MS)
    assert world.clock.now_ns() >= 150 * MS, "the run went on"
    assert [e.reason for e in source.events] == [f"voice not listening: {error!r}"]
    assert drive.halted and ("command", 0.0, 0.0) not in drive.calls[-1:], "halted as it ended"


# --- The listener's failures and the keys, through the arbiter -----------------------------------


class Keys:
    """The keys, as the arbiter sees them: a resume (Home) or a command on the tick it is told."""

    def __init__(self):
        self.resume = False
        self.command = None

    def step(self, now_ns, sensors):
        asked = Outputs(command=self.command, resume=self.resume)
        self.resume = False
        return asked


class Loop:
    """Voice and the keys at user priority over a drive's latch, ticked by hand 50 ms apart: the
    listener's own halts set the latch as a real drive's do, and the arbiter's halt and resume move
    it."""

    def __init__(self):
        self.clock = VirtualClock()
        self.inbox = Inbox()
        self.drive = SpyDrive()
        self.listener = VoiceListener(self.drive, self.clock, post=self.inbox.post)
        self.source = VoiceSource()
        self.keys = Keys()
        self.step = ArbiterStep(
            {"keys": (Priority.USER, self.keys), "voice": (Priority.USER, self.source)}
        )

    def tick(self, advance=True):
        sensors = Sensors(drive_halted=self.drive.halted, events=self.inbox.drain())
        asked = self.step.step(self.clock.now_ns(), sensors)
        if asked.halt:
            self.drive.halt()
        elif asked.resume:
            self.drive.resume()
        if advance:
            self.clock.sleep_ns(50 * MS)
        return asked

    def tick_after_each_post(self):
        """The worst a listener's thread can meet: a tick drains the inbox after every post."""

        def post(event):
            self.inbox.post(event)
            self.tick(advance=False)

        self.listener.post = post

    def lines(self):
        return [decision_line(d).split("s  ", 1)[1] for d in self.step.arbiter.decisions()]


def lag(loop):
    mic, recognizer = frames_on(loop.clock, delay_ns=300 * MS)
    listen(mic, recognizer, loop.listener)


def lost_audio(loop):
    mic, recognizer = frames_on(loop.clock)
    mic.lose(320)
    listen(mic, recognizer, loop.listener)


def error(loop):
    mic, recognizer = frames_on(loop.clock)
    mic.close()
    with pytest.raises(MicrophoneError) as raised:
        listen(mic, recognizer, loop.listener)
    loop.inbox.post(ListenFailed(raised.value))  # as the listener's thread does


@pytest.mark.parametrize("fail", [lag, lost_audio, error])
def test_the_keys_home_lifts_the_listeners_failure_halt_and_the_keys_drive(fail):
    loop = Loop()
    loop.tick()
    fail(loop)
    assert loop.drive.halted, "the listener halted the drive itself"
    assert loop.tick().command is None
    loop.keys.resume = True
    assert loop.tick().resume
    loop.keys.command = (0.1, 0.0)
    assert loop.tick().command == (0.1, 0.0)
    assert loop.lines() == [
        "drive stop accepted: halted outside the arbiter",
        "keys resume accepted: resumed",
        "keys drive accepted: took the drive",
    ], "a halt no source asked for: not voice's to hold"


def test_the_keys_home_does_not_lift_a_spoken_stop():
    loop = Loop()
    loop.tick()
    loop.listener.hear(text("stop", confidence=0.2, final=False))
    loop.tick()
    loop.keys.resume = True
    assert not loop.tick().resume
    assert loop.lines() == [
        "voice stop accepted: halted",
        "keys resume refused: held by voice (user)",
    ]


def test_a_listener_still_failing_does_not_halt_the_keys_again_until_it_recovered_and_failed():
    loop = Loop()
    mic = ClockMicrophone(loop.clock)
    recognizer = Delays(loop.clock, [300 * MS])
    listen(mic, recognizer, loop.listener)  # 300 ms behind: a failure halt
    loop.tick()
    loop.keys.resume = True
    loop.tick()
    loop.keys.command = (0.1, 0.0)
    listen(mic, recognizer, loop.listener)  # 280 ms behind: still failing
    listen(mic, recognizer, loop.listener)  # 260 ms behind: still failing
    for _ in range(3):
        assert loop.tick().command == (0.1, 0.0), "the keys drive while voice still fails"
    for _ in range(80):  # catching up, then over 1 s heard in time: recovered
        listen(mic, recognizer, loop.listener)
    assert not loop.drive.halted, "no halt while it caught up"
    recognizer.delays_ns = [300 * MS]
    listen(mic, recognizer, loop.listener)  # recovered, then behind again: a new failure halts
    loop.tick()
    assert loop.lines() == [
        "drive stop accepted: halted outside the arbiter",
        "keys resume accepted: resumed",
        "keys drive accepted: took the drive",
        "drive stop accepted: halted outside the arbiter",
        "keys drive ended: the drive was halted",
        "keys drive refused: halted",
    ]


@pytest.mark.parametrize("keys_hold", [True, False], ids=["the keys hold", "voice holds"])
def test_a_silent_listener_ends_voices_lease_without_a_halt_and_the_keys_drive(keys_hold):
    loop = Loop()
    loop.listener.post(Heard(0, text("robot forward"), Move(Direction.FORWARD)))
    loop.tick()  # voice takes the drive
    if keys_hold:
        loop.keys.command = (0.1, 0.0)
        loop.tick()  # the keys take its lease over
    for _ in range(10):  # the listener says nothing at all from now on
        asked = loop.tick()
        assert not asked.halt and not loop.drive.halted, "never halted"
    loop.keys.command = (0.1, 0.0)
    assert loop.tick().command == (0.1, 0.0), "the keys drive, with no Home"
    assert loop.source.events[-1].reason.startswith("voice not listening: recognition")
    assert not any("stop accepted" in line for line in loop.lines())


def test_a_resume_heard_while_failing_cannot_lift_the_halt_whatever_ticks_between_the_posts():
    loop = Loop()
    loop.tick()
    loop.tick_after_each_post()
    start = loop.clock.now_ns()
    resume = text("robot resume", at=start + 40 * MS)  # heard in the second frame
    mic, recognizer = frames_on(loop.clock, [resume], delay_ns=300 * MS)
    listen(mic, recognizer, loop.listener)  # 300 ms behind: a failure halt
    listen(mic, recognizer, loop.listener)  # still behind, with the resume
    assert loop.drive.halted, "nothing lifted the failure halt"
    assert loop.lines() == ["drive stop accepted: halted outside the arbiter"]
    assert (loop.source.events[-1].action, loop.source.events[-1].reason) == (
        Action.IGNORE,
        LISTENER_FAILING,
    )


def test_voices_resume_lifts_a_failure_halt_only_once_voice_has_recovered():
    loop = Loop()
    mic = ClockMicrophone(loop.clock)
    recognizer = Lags(loop.clock, [260 * MS])
    listen(mic, recognizer, loop.listener)  # a failure halt
    for _ in range(25):  # 0.5 s heard in time: not yet recovered
        listen(mic, recognizer, loop.listener)
    loop.listener.hear(text("robot resume"))
    loop.tick(advance=False)
    assert loop.drive.halted, "not before 1 s heard in time"
    for _ in range(25):  # 1 s heard in time: recovered
        listen(mic, recognizer, loop.listener)
    loop.listener.hear(text("robot resume"))
    assert loop.tick(advance=False).resume
    assert loop.lines() == [
        "drive stop accepted: halted outside the arbiter",
        "voice resume accepted: resumed",
    ], "voice's own resume lifts its failure halt, as the keys' Home does"
    assert [(e.action, e.reason) for e in loop.source.events] == [
        (Action.HALT, "recognition 260 ms behind the microphone"),
        (Action.IGNORE, LISTENER_FAILING),
        (Action.RESUME, "asked"),
    ]


def test_a_deaf_listener_halts_the_keys_once_and_their_home_lifts_it():
    # Voice holds no lease: the keys drive. The listener finishes no frame from the start.
    loop = Loop()
    loop.keys.command = (0.1, 0.0)
    halted = []
    for k in range(40):
        loop.keys.resume = k == 10
        loop.listener.check_listening()
        asked = loop.tick()
        halted.append(loop.drive.halted)
    assert asked.command == (0.1, 0.0), "the keys drive on, voice still deaf"
    assert halted.index(True) == 6, "halted on the first check past 250 ms of silence: 300 ms"
    assert halted[6:10] == [True] * 4 and not any(halted[10:]), "until the Home, and only once"
    assert loop.lines() == [
        "keys drive accepted: took the drive",
        "drive stop accepted: halted outside the arbiter",
        "keys drive ended: the drive was halted",
        "keys drive refused: halted",
        "keys resume accepted: resumed",
        "keys drive accepted: took the drive",
    ]
    assert [(e.action, e.reason) for e in loop.source.events] == [
        (Action.HALT, "not listening: no frame in 300 ms")
    ]


# --- The listener's thread -----------------------------------------------------------------------


class StillClock:
    """A clock at 0 for ever: the listener is never behind its frames."""

    clock_id = "still"

    def now_ns(self):
        return 0

    def sleep_ns(self, duration_ns):
        pass


class ThreadMicrophone:
    """Frames at time 0 on :class:`StillClock`: first ``frames`` as given (a number of samples
    dropped before each), then, with ``endless``, a new frame at every read; otherwise a read after
    them raises ``error``."""

    def __init__(self, dropped=(), *, endless=True, error=None):
        self._dropped = list(dropped)
        self._endless = endless
        self._error = error
        self.reads = 0
        self.closed = False

    @property
    def format(self):
        raise AssertionError("not needed")

    def read(self, samples):
        if self.closed:
            raise MicrophoneError("The microphone is closed.")
        self.reads += 1
        if self._dropped:
            dropped = self._dropped.pop(0)
        elif self._endless:
            dropped = 0
        else:
            raise self._error
        return AudioFrame(bytes(2 * samples), samples, 0, 0, StillClock.clock_id, dropped)

    def close(self):
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.close()


class Recognizer:
    """Hears nothing; with ``gate``, each accept waits for it to be set first."""

    def __init__(self, gate=None):
        self._gate = gate
        self.resets = 0
        self.inside = threading.Event()

    def accept(self, frame):
        self.inside.set()
        if self._gate is not None:
            self._gate.wait()
        return []

    def reset(self):
        self.resets += 1


def thread_listener():
    posts = Posts()
    return VoiceListener(HaltingDrive(posts), StillClock(), post=posts), posts


def test_the_thread_posts_each_frame_and_stops_with_its_microphone_closed():
    listener, posts = thread_listener()
    mic = ThreadMicrophone()
    listening = start_listening(mic, Recognizer(), listener)
    posts.wait_for(lambda events: len(events) >= 3)
    assert listening.alive
    assert listening.stop() is True
    assert not listening.alive and mic.closed
    assert listening.error is None
    assert set(map(type, posts.events)) == {Listened}


def test_the_thread_has_its_name_and_is_a_daemon():
    listener, posts = thread_listener()
    listening = start_listening(ThreadMicrophone(), Recognizer(), listener)
    try:
        names = {t.name: t.daemon for t in threading.enumerate()}
        assert names.get(THREAD_NAME) is True
        assert names.get(WATCH_THREAD_NAME) is True, "its watch too"
    finally:
        listening.stop()


def test_an_error_on_the_thread_halts_is_posted_as_listen_failed_and_ends_the_thread():
    error = MicrophoneError("the device went away")
    listener, posts = thread_listener()
    mic = ThreadMicrophone([0], endless=False, error=error)
    listening = start_listening(mic, Recognizer(), listener)
    posts.wait_for(lambda events: any(isinstance(e, ListenFailed) for e in events))
    assert listening.stop() is True
    kinds = [type(event) for event in posts.events]
    assert kinds == [Listened, VoiceFault, ListenFailed], "halted (posted first), then the failure"
    assert posts.events[-1].error is error and listening.error is error
    assert mic.closed


def test_lost_audio_reopens_the_microphone_and_the_thread_closes_the_new_one():
    listener, posts = thread_listener()
    first, second = ThreadMicrophone([320], endless=False), ThreadMicrophone()
    opened = []

    def reopen():
        assert first.closed, "the old microphone is closed first"
        opened.append(second)
        return second

    recognizer = Recognizer()
    listening = start_listening(first, recognizer, listener, reopen=reopen)
    posts.wait_for(lambda events: second.reads >= 2)
    assert listening.stop() is True
    assert opened == [second] and recognizer.resets == 1
    assert second.closed
    assert [(f.reason, f.halted) for f in posts.of(VoiceFault)] == [
        ("audio lost: 320 samples dropped", True)
    ]


def test_a_reopen_that_fails_is_posted_as_listen_failed_with_the_old_microphone_closed():
    listener, posts = thread_listener()
    mic = ThreadMicrophone([320], endless=False)
    error = MicrophoneError("no such device")

    def reopen():
        raise error

    listening = start_listening(mic, Recognizer(), listener, reopen=reopen)
    posts.wait_for(lambda events: any(isinstance(e, ListenFailed) for e in events))
    assert listening.stop() is True
    assert posts.events[-1] == ListenFailed(error) and listening.error is error
    assert mic.closed
    assert [(f.reason, f.halted) for f in posts.of(VoiceFault)] == [
        ("audio lost: 320 samples dropped", True)
    ], "one halt: the reopen fails during the run of failures"


def test_without_reopen_lost_audio_keeps_the_same_microphone():
    listener, posts = thread_listener()
    mic = ThreadMicrophone([320])
    listening = start_listening(mic, Recognizer(), listener)
    posts.wait_for(lambda events: mic.reads >= 3)
    assert listening.stop() is True
    assert mic.closed


def test_a_thread_stuck_in_the_recogniser_is_left_behind_and_stop_says_so():
    gate = threading.Event()
    listener, posts = thread_listener()
    mic = ThreadMicrophone()
    recognizer = Recognizer(gate)
    listening = start_listening(mic, recognizer, listener)
    assert recognizer.inside.wait(5.0)
    try:
        assert listening.stop(timeout_s=0.05) is False
        assert listening.alive and not mic.closed
    finally:
        gate.set()
    assert listening.stop() is True, "it ends after its frame once the recogniser returns"
    assert mic.closed


class SetClock(StillClock):
    """A clock at :attr:`now`, 0 until a test moves it."""

    def __init__(self):
        self.now = 0

    def now_ns(self):
        return self.now


class WatchedListener(VoiceListener):
    """A listener that counts its liveness checks, so a test can wait for some to have run."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._checked = threading.Condition()
        self.checks = 0

    def check_listening(self):
        super().check_listening()
        with self._checked:
            self.checks += 1
            self._checked.notify_all()

    def wait_for_checks(self, count):
        with self._checked:
            target = self.checks + count
            assert self._checked.wait_for(lambda: self.checks >= target, 5.0)


def test_the_watch_fails_a_hung_recogniser_once_and_its_late_frame_halts_no_more():
    gate = threading.Event()
    clock = SetClock()
    posts = Posts()
    drive = HaltingDrive(posts)
    listener = WatchedListener(drive, clock, post=posts)
    recognizer = Recognizer(gate)
    listening = start_listening(ThreadMicrophone(), recognizer, listener, watch_s=0.001)
    try:
        assert recognizer.inside.wait(5.0)
        clock.now = 300 * MS  # the recogniser hangs on the first frame
        posts.wait_for(lambda events: any(isinstance(e, VoiceFault) for e in events))
        clock.now = 600 * MS
        listener.wait_for_checks(5)
        assert posts.events == [VoiceFault(300 * MS, "not listening: no frame in 300 ms", True)]
    finally:
        gate.set()
    posts.wait_for(lambda events: sum(isinstance(e, Listened) for e in events) >= 2)
    assert listening.stop() is True
    later = posts.of(VoiceFault)[1:]
    assert later and all(not f.halted for f in later), "600 ms behind: failing, halting no more"
    assert drive.halts == 1 and drive.posted_before == [True]


def test_the_watch_ends_with_the_listeners_thread():
    listener, posts = thread_listener()
    error = MicrophoneError("the device went away")
    listening = start_listening(
        ThreadMicrophone([0], endless=False, error=error), Recognizer(), listener, watch_s=0.001
    )
    posts.wait_for(lambda events: any(isinstance(e, ListenFailed) for e in events))
    wait_until(lambda: WATCH_THREAD_NAME not in {thread.name for thread in threading.enumerate()})
    assert listening.stop() is True


def wait_until(predicate, timeout_s=5.0):
    """Wait, polling, until ``predicate()`` holds; fail after ``timeout_s``."""
    deadline = time.monotonic() + timeout_s
    while not predicate():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.001)


def test_the_watch_counts_the_silence_from_its_start_not_from_the_listeners():
    gate = threading.Event()
    clock = SetClock()
    posts = Posts()
    listener = WatchedListener(HaltingDrive(posts), clock, post=posts)
    clock.now = 1_000 * MS  # built a second before it starts listening
    listening = start_listening(ThreadMicrophone(), Recognizer(gate), listener, watch_s=0.001)
    try:
        listener.wait_for_checks(5)
        assert posts.events == []
    finally:
        gate.set()
    assert listening.stop() is True


class BrokenHaltDrive(SpyDrive):
    """A spy drive whose halt fails."""

    def halt(self):
        raise RuntimeError("the motor board went away")


def test_a_halt_that_fails_in_the_watch_is_posted_as_a_listen_failure():
    gate = threading.Event()
    clock = SetClock()
    posts = Posts()
    listener = VoiceListener(BrokenHaltDrive(), clock, post=posts)
    recognizer = Recognizer(gate)
    listening = start_listening(ThreadMicrophone(), recognizer, listener, watch_s=0.001)
    try:
        assert recognizer.inside.wait(5.0)
        clock.now = 300 * MS  # the recogniser hangs, and the watch's halt fails
        posts.wait_for(lambda events: any(isinstance(e, ListenFailed) for e in events))
        (failed,) = posts.of(ListenFailed)
        assert str(failed.error) == "the motor board went away"
    finally:
        gate.set()
    wait_until(lambda: not listening.alive)  # it ends after its frame, unasked
    assert listening.error is failed.error
    assert listening.stop() is True
    assert posts.of(ListenFailed) == [failed]


class BreakingRecognizer(Recognizer):
    """A gated recogniser that raises once let through."""

    def accept(self, frame):
        super().accept(frame)
        raise RuntimeError("the recogniser broke")


def test_the_first_error_is_kept_and_posted_once_when_the_thread_fails_after_the_watch():
    gate = threading.Event()
    clock = SetClock()
    posts = Posts()
    listener = VoiceListener(BrokenHaltDrive(), clock, post=posts)
    recognizer = BreakingRecognizer(gate)
    listening = start_listening(ThreadMicrophone(), recognizer, listener, watch_s=0.001)
    try:
        assert recognizer.inside.wait(5.0)
        clock.now = 300 * MS
        posts.wait_for(lambda events: any(isinstance(e, ListenFailed) for e in events))
    finally:
        gate.set()  # the thread's frame now raises too
    wait_until(lambda: not listening.alive)
    assert str(listening.error) == "the motor board went away"
    assert len(posts.of(ListenFailed)) == 1
    assert listening.stop() is True


class BlockingHaltDrive(SpyDrive):
    """A spy drive whose halt waits for :attr:`release`."""

    def __init__(self):
        super().__init__()
        self.entered = threading.Event()
        self.release = threading.Event()

    def halt(self):
        self.entered.set()
        assert self.release.wait(5.0)
        return super().halt()


def test_stop_reports_a_watch_stuck_in_the_drives_halt():
    gate = threading.Event()
    clock = SetClock()
    posts = Posts()
    drive = BlockingHaltDrive()
    listener = VoiceListener(drive, clock, post=posts)
    recognizer = Recognizer(gate)
    listening = start_listening(ThreadMicrophone(), recognizer, listener, watch_s=0.001)
    try:
        assert recognizer.inside.wait(5.0)
        clock.now = 300 * MS  # the watch fails, and its halt hangs
        assert drive.entered.wait(5.0)
        gate.set()  # the thread itself goes on, and ends when asked
        assert listening.stop(timeout_s=0.05) is False
        assert not listening.alive
    finally:
        gate.set()
        drive.release.set()
    assert listening.stop() is True


# --- End to end, in real time: the listener's thread beside the runner ----------------------------


class Duties:
    """A step that keeps the wheels' duties at each tick, on the loop's thread."""

    def __init__(self, step, board):
        self._step, self._board = step, board
        self.seen = []

    def step(self, now_ns, sensors):
        self.seen.append((now_ns, self._board.duty(0), self._board.duty(1)))
        return self._step.step(now_ns, sensors)


def test_a_spoken_resume_move_and_stop_drive_the_wheels_through_the_arbiter_in_real_time():
    clock = PauseSkippingClock()
    board = FakeMotorBoard(clock, channels=2)
    params = DriveParams(
        max_wheel_speed=0.5, max_accel=1000.0, watchdog_ns=300 * MS, period_ns=20 * MS
    )
    script = [
        text("robot resume", at=200 * MS),
        text("robot forward", at=300 * MS),
        text("stop", confidence=0.2, final=False, at=700 * MS),
    ]
    inbox = Inbox()
    with DifferentialDrive.on_board(board, 0, 1, clock, params) as drive:
        drive.start()
        halted_at = []

        class TimedHalt:
            """The listener's way to the drive: notes when each halt has returned."""

            def halt(self):
                drive.halt()
                halted_at.append(clock.now_ns())

        listener = VoiceListener(TimedHalt(), clock, post=inbox.post)
        source = VoiceSource(start_halted=True)
        arbitrated = ArbiterStep({"voice": (Priority.USER, source)})
        step = Duties(arbitrated, board)
        mic = ClockMicrophone(clock)
        listening = start_listening(mic, ScriptedRecognizer(script), listener)
        try:
            run_robot(
                step,
                HardwareBundle(drive=drive),
                RunParams(period_ns=50 * MS),
                clock=clock,
                inbox=inbox,
                until=lambda: not listening.alive,
                max_ns=1000 * MS,
            )
        finally:
            assert listening.stop() is True
    assert mic.closed
    lines = [decision_line(d).split("s  ", 1)[1] for d in arbitrated.arbiter.decisions()]
    assert lines == [
        "voice stop accepted: halted",
        "voice resume accepted: resumed",
        "voice drive accepted: took the drive",
        "voice stop accepted: halted",
        "voice drive ended: stopped by voice",
    ]
    assert not any(line.startswith(DRIVE) for line in lines), "the direct halt came with its stop"
    moved, stopped = source.events[2].time_ns, halted_at[0]
    turning = [now for now, left, right in step.seen if left and right]
    assert turning, "the wheels turned"
    assert moved <= turning[0] and turning[-1] <= stopped, "from the move to the stop"
    assert all(not (left or right) for now, left, right in step.seen if now > stopped), (
        "stopped at once by the listener's own halt"
    )
    assert [e.action.value for e in source.events] == ["halt", "resume", "move", "halt"]


# --- The robot's own sounds are not commands ----------------------------------------------------


def make_gated_listener(own_sound, clock=None, **settings):
    posts = Posts()
    drive = HaltingDrive(posts)
    listener = VoiceListener(
        drive,
        VirtualClock() if clock is None else clock,
        VoiceSettings(**settings),
        post=posts,
        own_sound=own_sound,
    )
    return listener, posts, drive


@pytest.mark.parametrize(
    "transcript",
    [
        text("robot forward"),
        text("robot turn left"),
        text("robot resume"),
        text("robot lights on"),
        text("robot go to kitchen"),
        text("robot explore"),
        text("hello there"),
        text("robot forward", confidence=0.2),
    ],
    ids=["move", "turn", "resume", "lights", "go to", "explore", "no command", "unsure"],
)
def test_what_is_heard_while_the_robot_sounds_is_posted_with_no_intent(transcript):
    listener, posts, drive = make_gated_listener(lambda time_ns: True, places=("kitchen",))
    listener.hear(transcript)
    assert posts.events == [Heard(0, transcript, None, OWN_SOUND)]
    assert OWN_SOUND == "heard while the robot was playing a sound"
    assert drive.halts == 0


@pytest.mark.parametrize(
    "transcript",
    [text("stop"), text("robot halt", confidence=0.1, final=False)],
    ids=["final", "partial and unsure"],
)
def test_a_stop_heard_while_the_robot_sounds_still_halts(transcript):
    listener, posts, drive = make_gated_listener(lambda time_ns: True)
    listener.hear(transcript)
    assert posts.events == [VoiceHalt(0, "stop heard", transcript)] and drive.halts == 1


def test_a_partial_transcript_heard_while_the_robot_sounds_is_dropped_as_ever():
    listener, posts, _ = make_gated_listener(lambda time_ns: True)
    listener.hear(text("robot forward", final=False))
    assert posts.events == []


SOUND_END_NS = 2000 * MS
TAIL_NS = 500 * MS


@pytest.mark.parametrize(
    ("speech_end_ns", "heard_ns", "own"),
    [
        (999 * MS, 1900 * MS, False),  # said before the sound, returned during it
        (1000 * MS, 1900 * MS, True),
        (SOUND_END_NS + TAIL_NS, 3400 * MS, True),  # the tail's last instant, returned long after
        (SOUND_END_NS + TAIL_NS + 1, 3400 * MS, False),
        (None, 1500 * MS, True),  # a recogniser that gives no speech end: when it was returned
        (None, 3400 * MS, False),
        (0, 1500 * MS, False),  # a speech end of 0 is one, not a missing one
    ],
)
def test_the_gate_judges_when_the_words_ended(speech_end_ns, heard_ns, own):
    log = SoundLog(tail_ns=TAIL_NS)
    log.started(1000 * MS)
    log.ended(SOUND_END_NS)
    listener, posts, _ = make_gated_listener(log.covers)
    heard = Transcript("robot forward", 0.9, True, heard_ns, speech_end_ns)
    listener.hear(heard)
    expected = (None, OWN_SOUND) if own else (Move(Direction.FORWARD), "")
    assert [(e.intent, e.reason) for e in posts.of(Heard)] == [expected]


def test_the_robots_own_sound_is_the_reason_given_while_the_listener_is_failing_too():
    listener, posts, _ = make_gated_listener(lambda time_ns: True)
    listener.fail("audio lost")
    listener.hear(text("robot forward"))
    assert posts.of(Heard)[0].reason == OWN_SOUND


def test_voice_records_what_it_ignored_of_its_own_sound():
    listener, posts, _ = make_gated_listener(lambda time_ns: True)
    listener.hear(text("robot forward"))
    source = VoiceSource(VoiceSettings())
    outputs = source.step(0, Sensors(events=tuple(posts.events)))
    assert outputs == Outputs(), "nothing is asked of the arbiter"
    assert [(e.action, e.reason) for e in source.events] == [(Action.IGNORE, OWN_SOUND)]
