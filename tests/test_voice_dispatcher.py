"""rl_hardware.voice: the dispatcher's safety rules, the listen loop and the scripted recogniser.

Everything runs on one VirtualClock: the drive ticks on it every 20 ms (as the virtual robot ticks it),
the microphone double waits on it, and a slow recogniser sleeps on it. The drive has no ramp to speak
of (``max_accel`` 1000 m/s^2), so a duty shows the command one tick later.
"""

import math
from dataclasses import dataclass

import pytest

from rl_hardware.drive import DifferentialDrive, DriveParams
from rl_hardware.fake_gpio import FakeChip, VirtualClock
from rl_hardware.fake_motors import FakeMotorBoard
from rl_hardware.led import Led
from rl_hardware.motors import Commands, DriveLike
from rl_hardware.voice.dispatcher import (
    MAX_LEASE_NS,
    Action,
    VoiceDispatcher,
    VoiceSettings,
    listen,
)
from rl_hardware.voice.fake_speech import FrameSeen, ScriptedRecognizer
from rl_hardware.voice.intents import STOP_WORDS, Direction, Lights, Move, Stop
from rl_hardware.voice.speech import SpeechRecognizer, Transcript
from rl_navigation.sim.odometry import WheelOdometry
from tests.voice_doubles import ClockMicrophone

MS = 1_000_000
PERIOD_NS = 20 * MS
LED_LINE = 0
# 0.2 m/s on wheels of 0.5 m/s at full duty.
FORWARD_DUTY = 0.4
# pi/4 rad/s on a 0.2 m wheel base: each wheel at 0.1 * pi/4 m/s, over 0.5 m/s.
TURN_DUTY = 0.1 * (math.pi / 4) / 0.5


@dataclass
class Rig:
    clock: VirtualClock
    board: FakeMotorBoard
    drive: DifferentialDrive
    chip: FakeChip
    led: Led
    dispatcher: VoiceDispatcher
    mic: ClockMicrophone

    def duties(self):
        return self.board.duty(0), self.board.duty(1)

    def hear(self, text, *, confidence=0.9, final=True):
        self.dispatcher.handle(Transcript(text, confidence, final, self.clock.now_ns()))

    def run(self, recognizer, duration_ns):
        """Run the listen loop until ``duration_ns`` from now."""
        until = self.clock.now_ns() + duration_ns
        while self.clock.now_ns() < until:
            listen(self.mic, recognizer, self.dispatcher)

    def wait(self, duration_ns):
        self.clock.sleep_ns(duration_ns)


def _every(clock, period_ns, action):
    def run():
        action()
        clock.schedule(clock.now_ns() + period_ns, run)

    clock.schedule(clock.now_ns() + period_ns, run)


@pytest.fixture
def make_rig():
    rigs = []

    def make(*, lights=True, **settings):
        clock = VirtualClock()
        board = FakeMotorBoard(clock, channels=2)
        params = DriveParams(
            max_wheel_speed=0.5,
            max_accel=1000.0,
            watchdog_ns=500 * MS,
            period_ns=PERIOD_NS,
            odometry=WheelOdometry(wheel_base=0.2),
        )
        drive = DifferentialDrive.on_board(board, 0, 1, clock, params)
        _every(clock, PERIOD_NS, drive.tick)
        chip = FakeChip(clock)
        led = Led.on_chip(chip, LED_LINE, clock)
        dispatcher = VoiceDispatcher(
            drive, clock, VoiceSettings(**settings), lights=led if lights else None
        )
        rig = Rig(clock, board, drive, chip, led, dispatcher, ClockMicrophone(clock))
        rigs.append(rig)
        return rig

    yield make
    for rig in rigs:
        rig.led.close()
        rig.drive.close()


def silence():
    return ScriptedRecognizer([])


def actions(rig):
    return [event.action for event in rig.dispatcher.events]


# --- The protocols --------------------------------------------------------------------------------


def test_the_drive_is_a_drive_like_and_the_scripted_recogniser_a_recogniser(make_rig):
    rig = make_rig()
    assert isinstance(rig.drive, DriveLike) and isinstance(rig.drive, Commands)
    assert isinstance(silence(), SpeechRecognizer)


# --- Stop ------------------------------------------------------------------------------------------


@pytest.mark.parametrize("confidence", [0.01, 0.0, None])
@pytest.mark.parametrize("final", [False, True])
@pytest.mark.parametrize("text", ["stop", "uh freeze", "robot forward stop", "HALT!"])
def test_a_stop_at_any_confidence_partial_or_final_halts_at_once(make_rig, confidence, final, text):
    rig = make_rig()
    rig.hear("robot forward")
    rig.wait(100 * MS)
    assert rig.duties() == (FORWARD_DUTY, FORWARD_DUTY), "moving before the stop"
    rig.hear(text, confidence=confidence, final=final)
    assert rig.drive.halted, f"{text!r} (confidence {confidence}, final {final}) should halt"
    assert rig.duties() == (0.0, 0.0), "both motors zeroed at once, not on the next tick"
    assert rig.board.writes[-1].time_ns == rig.clock.now_ns(), "the zero was written now"
    assert rig.dispatcher.events[-1].action is Action.HALT


def test_a_stop_heard_while_already_halted_is_not_reported_as_a_halt(make_rig):
    rig = make_rig()
    rig.hear("stop", final=False)
    rig.hear("stop")  # the final of the same utterance: the drive is already halted
    rig.drive.resume()
    rig.drive.halt()  # another source
    rig.hear("halt")
    assert rig.drive.halted
    assert actions(rig) == [Action.HALT, Action.IGNORE, Action.IGNORE], (
        "only the stop whose halt set the latch is reported as a halt"
    )
    assert all("already halted" in event.reason for event in rig.dispatcher.events[1:])


def test_a_partial_stop_during_a_lease_clears_the_lease(make_rig):
    rig = make_rig()
    rig.hear("robot forward")
    rig.run(silence(), 500 * MS)
    rig.hear("stop", confidence=0.2, final=False)
    assert not rig.dispatcher.lease_active, "a stop ends the voice command's lease"
    rig.hear("robot resume")
    assert not rig.drive.halted
    rig.run(silence(), 1000 * MS)
    assert rig.duties() == (0.0, 0.0), (
        "after a stop and a resume the robot stays still: the old lease must not drive it again"
    )


# --- The motion gate -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text, confidence, final, why",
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
def test_a_drive_command_that_fails_the_gate_does_nothing(make_rig, text, confidence, final, why):
    rig = make_rig()
    rig.hear(text, confidence=confidence, final=final)
    rig.wait(200 * MS)
    assert rig.duties() == (0.0, 0.0), f"{text!r} should not move the robot: {why}"
    assert Action.MOVE not in actions(rig)


@pytest.mark.parametrize(
    "text, confidence, final, reason",
    [
        ("robot forward", 0.59, True, "not confident enough"),
        ("robot forward", None, True, "not confident enough"),
        ("robot dance", 0.95, True, "no command"),
        ("robot forward", 0.95, False, None),  # a partial is not recorded
    ],
)
def test_a_declined_command_says_why(make_rig, text, confidence, final, reason):
    rig = make_rig()
    rig.hear(text, confidence=confidence, final=final)
    reasons = [(e.action, e.reason) for e in rig.dispatcher.events]
    assert reasons == ([] if reason is None else [(Action.IGNORE, reason)])


@pytest.mark.parametrize(
    "confidence, settings",
    [(0.6, {}), (None, {"allow_unscored": True}), (0.3, {"min_confidence": 0.25})],
)
def test_a_drive_command_that_passes_the_gate_moves(make_rig, confidence, settings):
    rig = make_rig(**settings)
    rig.hear("robot forward", confidence=confidence)
    rig.wait(100 * MS)
    assert rig.duties() == (FORWARD_DUTY, FORWARD_DUTY)
    assert rig.dispatcher.events[-1].action is Action.MOVE
    assert rig.dispatcher.events[-1].intent == Move(Direction.FORWARD)


def test_a_partial_transcript_without_a_stop_word_is_not_recorded(make_rig):
    rig = make_rig()
    rig.hear("robot for", final=False)
    assert rig.dispatcher.events == [], "partials arrive every frame; only a stop in one matters"


def test_another_wake_word_is_honoured(make_rig):
    rig = make_rig(wake_word="computer")
    rig.hear("robot forward")
    rig.hear("computer forward")
    rig.wait(100 * MS)
    assert rig.duties() == (FORWARD_DUTY, FORWARD_DUTY)
    assert actions(rig) == [Action.IGNORE, Action.MOVE]


# --- Leases ----------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text, duties, lease_ns",
    [
        ("robot forward", (FORWARD_DUTY, FORWARD_DUTY), 3000 * MS),
        ("robot back", (-FORWARD_DUTY, -FORWARD_DUTY), 3000 * MS),
        ("robot turn left", (-TURN_DUTY, TURN_DUTY), 2000 * MS),
        ("robot right", (TURN_DUTY, -TURN_DUTY), 2000 * MS),
    ],
)
def test_a_voice_command_lasts_its_lease_then_stops_with_one_zero_command(
    make_rig, text, duties, lease_ns
):
    rig = make_rig()
    rig.hear(text)
    rig.run(silence(), lease_ns - 40 * MS)
    assert rig.duties() == pytest.approx(duties), (
        "the loop re-sends the command, so it outlives the 500 ms watchdog until the lease ends"
    )
    rig.run(silence(), 80 * MS)
    assert rig.duties() == (0.0, 0.0), "at the lease's end the dispatcher commands a stop"
    assert actions(rig).count(Action.LEASE_END) == 1
    assert not rig.drive.halted, "a lease ends with a ramped stop, not a halt"
    rig.run(silence(), 1000 * MS)
    assert actions(rig).count(Action.LEASE_END) == 1, "the zero command is sent once"


def test_a_new_command_replaces_the_lease(make_rig):
    rig = make_rig()
    rig.hear("robot forward")
    rig.run(silence(), 2000 * MS)
    rig.hear("robot left")
    rig.run(silence(), 1500 * MS)
    assert rig.duties() == pytest.approx((-TURN_DUTY, TURN_DUTY)), "turning, 3.5 s after forward"


# --- The listen loop's own stops -------------------------------------------------------------------


class HangsOnce:
    """A recogniser that hangs once, for ``hang_ns``, on the first frame from ``at_ns``."""

    def __init__(self, clock, inner, at_ns, hang_ns):
        self.clock, self.inner, self.at_ns, self.hang_ns = clock, inner, at_ns, hang_ns
        self.hung = False

    def accept(self, frame):
        if not self.hung and frame.timestamp_ns >= self.at_ns:
            self.hung = True
            self.clock.sleep_ns(self.hang_ns)
        return self.inner.accept(frame)

    def reset(self):
        self.inner.reset()


def test_a_hung_recogniser_lets_the_watchdog_stop_the_motors_then_the_loop_halts(make_rig):
    rig = make_rig()
    rig.hear("robot forward")
    recognizer = HangsOnce(rig.clock, silence(), at_ns=1000 * MS, hang_ns=1000 * MS)
    rig.run(recognizer, 2100 * MS)
    zero_writes = [w.time_ns for w in rig.board.writes if w.duty == 0.0 and w.time_ns > 900 * MS]
    assert zero_writes, "the motors were zeroed during the hang"
    # The last refresh was at the end of the frame before the hang (1.0 s); the watchdog fires on the
    # first tick 500 ms after it.
    assert 1500 * MS <= zero_writes[0] <= 1520 * MS, (
        f"the watchdog should zero the motors 500 ms after the last refresh, at {zero_writes[0]} ns"
    )
    assert rig.drive.halted, "once the recogniser returns 1 s late, the loop halts"
    assert "behind" in rig.dispatcher.events[-1].reason


def test_a_recogniser_falling_behind_real_time_halts_once_the_lag_passes_its_limit(make_rig):
    rig = make_rig()
    recognizer = ScriptedRecognizer(
        [Transcript("robot forward", 0.9, True, 0)], clock=rig.clock, delay_ns=30 * MS
    )
    # 30 ms of recognition per 20 ms frame: the lag after frame k is 20 + 10 k ms, so 250 ms is
    # passed on frame 24 (260 ms).
    for _ in range(23):
        listen(rig.mic, recognizer, rig.dispatcher)
    assert not rig.drive.halted, "250 ms behind is within the limit"
    assert rig.clock.now_ns() > 500 * MS, "past the watchdog's 500 ms ..."
    assert rig.duties() == (FORWARD_DUTY, FORWARD_DUTY), "... and still driven: the loop refreshed"
    listen(rig.mic, recognizer, rig.dispatcher)
    assert rig.drive.halted, "260 ms behind passes the 250 ms limit"
    assert rig.duties() == (0.0, 0.0)
    event = rig.dispatcher.events[-1]
    assert event.action is Action.HALT and "behind" in event.reason


@pytest.mark.parametrize("extra_ns, halts", [(0, False), (1, True)])
def test_a_lag_of_exactly_the_limit_is_within_it(make_rig, extra_ns, halts):
    rig = make_rig()
    # The frame ends at 20 ms; recognition takes 250 ms (+ 1 ns): the loop is then 250 ms (+ 1 ns)
    # behind.
    recognizer = ScriptedRecognizer([], clock=rig.clock, delay_ns=250 * MS + extra_ns)
    listen(rig.mic, recognizer, rig.dispatcher)
    assert rig.drive.halted is halts, f"{250 * MS + extra_ns} ns behind: halted should be {halts}"


def test_a_frame_from_another_clock_is_refused_and_halts(make_rig):
    rig = make_rig()
    rig.hear("robot forward")
    rig.wait(100 * MS)
    with pytest.raises(ValueError, match="clock"):
        listen(ClockMicrophone(VirtualClock()), silence(), rig.dispatcher)
    assert rig.drive.halted, "a frame timed on another clock cannot be checked for lag"


def test_lost_audio_halts(make_rig):
    rig = make_rig()
    rig.hear("robot forward")
    rig.run(silence(), 200 * MS)
    rig.mic.lose(320)
    listen(rig.mic, silence(), rig.dispatcher)
    assert rig.drive.halted, "a stop word may have been in the lost audio"
    assert "audio lost" in rig.dispatcher.events[-1].reason


@pytest.mark.parametrize("texts", [["robot resume"], ["robot resume", "robot forward"]])
def test_what_is_heard_in_a_frame_that_lost_audio_cannot_release_its_halt(make_rig, texts):
    rig = make_rig()
    rig.hear("robot forward")
    rig.run(silence(), 200 * MS)
    rig.mic.lose(320)
    heard = ScriptedRecognizer([Transcript(text, 0.9, True, 0) for text in texts])
    listen(rig.mic, heard, rig.dispatcher)
    assert rig.drive.halted, "the lost audio may have held a stop said after the resume"
    rig.run(silence(), 200 * MS)
    assert rig.duties() == (0.0, 0.0)


def test_the_loop_records_one_halt_while_it_stays_halted(make_rig):
    rig = make_rig()
    for _ in range(3):
        rig.mic.lose(320)
        listen(rig.mic, silence(), rig.dispatcher)
    assert actions(rig) == [Action.HALT], "a halt is reported when it happens, not every frame"


class Broken:
    def accept(self, frame):
        raise RuntimeError("model crashed")

    def reset(self):
        pass


class BrokenMicrophone(ClockMicrophone):
    def read(self, samples):
        raise OSError("device unplugged")


def test_a_recogniser_error_halts_the_drive_and_propagates(make_rig):
    rig = make_rig()
    rig.hear("robot forward")
    rig.wait(100 * MS)
    with pytest.raises(RuntimeError, match="model crashed"):
        listen(rig.mic, Broken(), rig.dispatcher)
    assert rig.drive.halted and rig.duties() == (0.0, 0.0)


def test_a_microphone_error_halts_the_drive_and_propagates(make_rig):
    rig = make_rig()
    rig.hear("robot forward")
    rig.wait(100 * MS)
    with pytest.raises(OSError, match="unplugged"):
        listen(BrokenMicrophone(rig.clock), silence(), rig.dispatcher)
    assert rig.drive.halted and rig.duties() == (0.0, 0.0)


class HaltFails:
    """A drive whose halt raises, for the error path."""

    halted = False

    def halt(self) -> bool:
        raise OSError("bus error")

    def command(self, v, omega):
        pass

    def resume(self):
        pass


def test_a_failed_halt_after_an_error_is_noted_on_the_first_error():
    clock = VirtualClock()
    dispatcher = VoiceDispatcher(HaltFails(), clock)
    with pytest.raises(RuntimeError, match="model crashed") as caught:
        listen(ClockMicrophone(clock), Broken(), dispatcher)
    assert any("bus error" in note for note in caught.value.__notes__), (
        "the halt's failure is reported, and the first error is the one raised"
    )


def test_listen_hands_each_transcript_to_the_dispatcher_and_returns_the_frame(make_rig):
    rig = make_rig()
    recognizer = ScriptedRecognizer([Transcript("robot forward", 0.9, True, 30 * MS)])
    first = listen(rig.mic, recognizer, rig.dispatcher)
    assert actions(rig) == [], "the command is due at 30 ms, after the first frame's end"
    second = listen(rig.mic, recognizer, rig.dispatcher)
    assert actions(rig) == [Action.MOVE], "delivered with the frame ending at or after 30 ms"
    assert (first.end_ns, second.end_ns) == (20 * MS, 40 * MS)


# --- Halt and resume -------------------------------------------------------------------------------


def test_a_move_while_halted_is_dropped_and_reported(make_rig):
    rig = make_rig()
    rig.hear("stop")
    rig.hear("robot forward")
    rig.wait(100 * MS)
    assert rig.duties() == (0.0, 0.0)
    event = rig.dispatcher.events[-1]
    assert event.action is Action.IGNORE and "halted" in event.reason


def test_voice_resume_releases_a_voice_halt_and_leaves_the_robot_still(make_rig):
    rig = make_rig()
    rig.hear("robot forward")
    rig.wait(100 * MS)
    rig.hear("stop")
    rig.hear("robot resume")
    assert not rig.drive.halted
    rig.run(silence(), 200 * MS)
    assert rig.duties() == (0.0, 0.0), "resume does not move the robot"
    rig.hear("robot forward")
    rig.wait(100 * MS)
    assert rig.duties() == (FORWARD_DUTY, FORWARD_DUTY)


def test_voice_resume_ignores_a_low_confidence_or_partial_resume(make_rig):
    rig = make_rig()
    rig.hear("stop")
    rig.hear("robot resume", confidence=0.3)
    rig.hear("robot resume", final=False)
    assert rig.drive.halted, "resume is the dangerous direction: it passes the same gate as a move"


def test_voice_resume_does_not_release_a_halt_from_another_source(make_rig):
    rig = make_rig()
    rig.drive.halt()  # a stop button, a planner
    rig.hear("stop")  # said while already halted: the halt is still not voice's
    rig.hear("robot resume")
    assert rig.drive.halted, "voice must not release a halt it did not set"
    event = rig.dispatcher.events[-1]
    assert event.action is Action.IGNORE and "another source" in event.reason


def test_a_stop_heard_as_another_source_halts_is_not_claimed_by_voice(make_rig):
    """The race the halt's return value closes: the drive is halted elsewhere between voice seeing it
    running and voice's own halt, so voice's halt sets nothing and must not claim the latch."""
    rig = make_rig()
    seen = []

    class HaltedJustBefore:
        """The drive as voice sees it: running when looked at, halted by another source at once."""

        def __init__(self, drive):
            self._drive = drive

        @property
        def halted(self):
            seen.append(self._drive.halted)
            return self._drive.halted

        def halt(self):
            self._drive.halt()  # another source, just before voice
            return self._drive.halt()

        def command(self, v, omega):
            self._drive.command(v, omega)

        def resume(self):
            self._drive.resume()

    dispatcher = VoiceDispatcher(HaltedJustBefore(rig.drive), rig.clock)
    dispatcher.handle(Transcript("stop", None, True, 0))
    dispatcher.handle(Transcript("robot resume", 0.9, True, 0))
    assert rig.drive.halted, "voice's halt set nothing, so its resume must not release the latch"
    assert dispatcher.events[-1].reason == "halted by another source"


def test_a_later_halt_from_another_source_is_not_released_by_voice(make_rig):
    rig = make_rig()
    rig.hear("stop")
    rig.drive.resume()  # released elsewhere
    listen(rig.mic, silence(), rig.dispatcher)  # the loop sees the drive running again
    rig.drive.halt()  # halted elsewhere
    rig.hear("robot resume")
    assert rig.drive.halted, "the voice halt ended when the drive ran again"


def test_resume_when_not_halted_is_reported_and_harmless(make_rig):
    rig = make_rig()
    rig.hear("robot resume")
    assert not rig.drive.halted
    event = rig.dispatcher.events[-1]
    assert event.action is Action.IGNORE and "not halted" in event.reason


def test_a_halt_from_another_source_ends_the_lease(make_rig):
    rig = make_rig()
    rig.hear("robot forward")
    rig.run(silence(), 200 * MS)
    rig.drive.halt()  # a stop button, a planner
    rig.run(silence(), 40 * MS)  # the loop sees the halt
    rig.drive.resume()
    rig.run(silence(), 200 * MS)
    assert rig.duties() == (0.0, 0.0), "after an outside halt the voice lease must not resume"


# --- Lights ----------------------------------------------------------------------------------------


def test_lights_follow_the_commands(make_rig):
    rig = make_rig()
    rig.hear("robot lights on")
    assert rig.chip.level(LED_LINE), "the LED is lit"
    rig.hear("robot turn off the lights")
    assert not rig.chip.level(LED_LINE)
    assert actions(rig) == [Action.LIGHTS, Action.LIGHTS]


def test_lights_without_an_led_are_reported(make_rig):
    rig = make_rig(lights=False)
    rig.hear("robot lights on")
    event = rig.dispatcher.events[-1]
    assert event.action is Action.IGNORE and "no lights" in event.reason


def test_lights_work_while_halted(make_rig):
    rig = make_rig()
    rig.hear("stop")
    rig.hear("robot lights on")
    assert rig.chip.level(LED_LINE), "lights are not motion: a halt does not block them"


# --- Settings --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "field, value",
    [
        ("forward_speed", 0.0),
        ("forward_speed", math.nan),
        ("forward_speed", math.inf),
        ("turn_rate", -1.0),
        ("move_lease_ns", 0),
        ("turn_lease_ns", 1.5e9),
        ("max_lag_ns", True),
        ("min_confidence", 1.5),
        ("min_confidence", -0.1),
        ("min_confidence", math.nan),
        ("move_lease_ns", MAX_LEASE_NS + 1),
        ("turn_lease_ns", MAX_LEASE_NS + 1),
        ("allow_unscored", 1),
        ("allow_unscored", "yes"),
        ("wake_word", None),
        ("wake_word", ""),
        ("wake_word", " ?! "),
        ("wake_word", "robot stop"),
        ("wake_word", "Halt"),
        ("stop_words", frozenset()),
        ("stop_words", "stop"),  # a string is not a set of words
        ("stop_words", frozenset({"Stop"})),  # not normalised
        ("stop_words", frozenset({"stop now"})),  # one word each
        ("stop_words", frozenset({""})),
        ("stop_words", frozenset({3})),
        ("stop_words", frozenset({"robot"})),  # the wake word would halt every command
        ("stop_words", frozenset({"stop", "back"})),  # "robot back" would halt
        ("stop_words", frozenset({"lights"})),
        ("stop_words", frozenset({"unk"})),  # what a recogniser hears in noise ("[unk]")
    ],
)
def test_settings_refuse_values_out_of_range(field, value):
    with pytest.raises(ValueError, match=field):
        VoiceSettings(**{field: value})


def test_a_lease_of_exactly_the_maximum_is_accepted():
    settings = VoiceSettings(move_lease_ns=MAX_LEASE_NS, turn_lease_ns=MAX_LEASE_NS)
    assert MAX_LEASE_NS == 3000 * MS, "the approved bound: 3 s, 0.6 m at the default speed"
    assert settings.move_lease_ns == settings.turn_lease_ns == MAX_LEASE_NS


def test_the_default_settings_are_the_agreed_ones():
    settings = VoiceSettings()
    assert settings.forward_speed == 0.2 and settings.turn_rate == pytest.approx(math.pi / 4)
    assert (settings.move_lease_ns, settings.turn_lease_ns) == (3000 * MS, 2000 * MS)
    assert settings.min_confidence == 0.6 and settings.allow_unscored is False
    assert settings.wake_word == "robot" and settings.max_lag_ns == 250 * MS
    assert settings.stop_words == STOP_WORDS == {"stop", "halt", "freeze"}


def test_settings_take_stop_words_from_any_collection_of_words():
    assert VoiceSettings(stop_words=["whoa", "enough"]).stop_words == frozenset({"whoa", "enough"})


def test_a_wake_word_holding_a_configured_stop_word_is_refused_by_the_settings():
    with pytest.raises(ValueError, match="wake_word"):
        VoiceSettings(wake_word="hey whoa", stop_words=frozenset({"whoa"}))
    assert VoiceSettings(wake_word="halt", stop_words=frozenset({"whoa"})).wake_word == "halt"


def test_configured_stop_words_halt_and_the_default_ones_do_not(make_rig):
    rig = make_rig(stop_words=frozenset({"whoa"}))
    rig.hear("robot forward")
    rig.hear("stop", confidence=0.99)
    assert rig.dispatcher.lease_active, "'stop' is no stop word here: a final without a command"
    rig.hear("whoa", final=False, confidence=None)
    assert rig.drive.halted
    assert actions(rig) == [Action.MOVE, Action.IGNORE, Action.HALT]


# --- The scripted recogniser -----------------------------------------------------------------------


def test_the_scripted_recogniser_delivers_each_transcript_with_the_first_frame_ending_after_it():
    clock = VirtualClock()
    mic = ClockMicrophone(clock)
    first = Transcript("robot lights on", 0.9, True, 10 * MS)
    second = Transcript("stop", None, False, 20 * MS)
    third = Transcript("robot forward", 0.8, True, 50 * MS)
    recognizer = ScriptedRecognizer([first, second, third])
    results = [recognizer.accept(mic.read(320)) for _ in range(4)]
    assert results == [[first, second], [], [third], []], "due at or before the frame's end"


def test_the_scripted_recogniser_records_the_frames_it_was_given():
    clock = VirtualClock()
    mic = ClockMicrophone(clock)
    recognizer = ScriptedRecognizer([], keep_pcm=True)
    recognizer.accept(mic.read(320))
    mic.lose(160)
    recognizer.accept(mic.read(320))
    assert recognizer.frames == [
        FrameSeen(0, 20 * MS, 320, 0),
        FrameSeen(30 * MS, 50 * MS, 320, 160),
    ]
    assert recognizer.pcm == [bytes(640), bytes(640)]


def test_the_scripted_recogniser_keeps_no_audio_unless_asked():
    clock = VirtualClock()
    recognizer = ScriptedRecognizer([])
    recognizer.accept(ClockMicrophone(clock).read(320))
    assert recognizer.pcm == []


def test_the_scripted_recogniser_sleeps_its_delay_on_the_clock():
    clock = VirtualClock()
    recognizer = ScriptedRecognizer([], clock=clock, delay_ns=30 * MS)
    recognizer.accept(ClockMicrophone(clock).read(320))
    assert clock.now_ns() == 50 * MS


def test_the_scripted_recogniser_refuses_a_bad_script_or_delay():
    with pytest.raises(ValueError, match="time order"):
        ScriptedRecognizer([Transcript("a", None, True, 2), Transcript("b", None, True, 1)])
    with pytest.raises(ValueError, match="clock"):
        ScriptedRecognizer([], delay_ns=1)
    with pytest.raises(ValueError, match="negative"):
        ScriptedRecognizer([], clock=VirtualClock(), delay_ns=-1)


def test_resetting_the_scripted_recogniser_keeps_its_script():
    clock = VirtualClock()
    transcript = Transcript("stop", None, True, 30 * MS)
    recognizer = ScriptedRecognizer([transcript])
    mic = ClockMicrophone(clock)
    recognizer.accept(mic.read(320))
    recognizer.reset()
    assert recognizer.accept(mic.read(320)) == [transcript], "the script is keyed on time"


# --- What the gate lets through, without a drive -------------------------------------------------


INTENT_CASES = [
    (Transcript("stop", None, False, 0), Stop()),  # a partial, unscored stop
    (Transcript("robot forward stop", 0.1, True, 0), Stop()),
    (Transcript("robot forward", 0.9, True, 0), Move(Direction.FORWARD)),
    (Transcript("robot forward", 0.9, False, 0), None),  # a partial moves nothing
    (Transcript("robot forward", 0.5, True, 0), None),  # not confident enough
    (Transcript("robot forward", None, True, 0), None),  # unscored
    (Transcript("forward", 0.9, True, 0), None),  # no wake word
    (Transcript("robot lights on", 0.6, True, 0), Lights(on=True)),
]


@pytest.mark.parametrize("transcript, intent", INTENT_CASES)
def test_the_settings_say_which_intent_a_transcript_would_be_acted_on_as(transcript, intent):
    assert VoiceSettings().intent_of(transcript) == intent


@pytest.mark.parametrize("transcript, intent", INTENT_CASES)
def test_the_dispatcher_acts_on_what_the_settings_say(make_rig, transcript, intent):
    """One rule: on a running drive, the dispatcher acts on exactly ``intent_of``'s answer."""
    rig = make_rig()
    rig.dispatcher.handle(transcript)
    acted = [(e.action, e.intent) for e in rig.dispatcher.events if e.action is not Action.IGNORE]
    expected = {
        Stop: Action.HALT,
        Move: Action.MOVE,
        Lights: Action.LIGHTS,
    }
    assert acted == ([] if intent is None else [(expected[type(intent)], intent)])


def test_the_gate_follows_the_settings():
    settings = VoiceSettings(wake_word="rover", stop_words=frozenset({"whoa"}), allow_unscored=True)
    assert settings.intent_of(Transcript("rover forward", None, True, 0)) == Move(Direction.FORWARD)
    assert settings.intent_of(Transcript("whoa", None, False, 0)) == Stop()
    assert settings.intent_of(Transcript("stop", 1.0, True, 0)) is None


def test_a_transcript_built_without_the_speech_end_does_not_know_it():
    transcript = Transcript("stop", 0.9, True, 5)
    assert transcript.speech_end_ns is None
    assert Transcript("stop", 0.9, True, 5, 3).speech_end_ns == 3
