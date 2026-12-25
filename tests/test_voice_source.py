"""rl_hardware.voice.source: the listener's events folded into one request to the arbiter each tick.

Pure: the events are made by hand and the source is ticked by hand, at the listen tool's 50 ms tick
and at the virtual command line's 100 ms.
"""

import pytest

from rl_hardware.runtime import Outputs, Sensors
from rl_hardware.voice.events import Action, Heard, Listened, ListenFailed, VoiceFault, VoiceHalt
from rl_hardware.voice.intents import Direction, Explore, GoTo, Lights, Move, Resume, Stop
from rl_hardware.voice.settings import VoiceSettings
from rl_hardware.voice.source import VoiceSource
from rl_hardware.voice.speech import Transcript

MS = 1_000_000
SETTINGS = VoiceSettings()
FORWARD = (SETTINGS.forward_speed, 0.0)
SAME_TICK = "a stop heard in the same tick"
FAILING = "the listener failing in the same tick"


def heard(intent, time_ns=0, text="robot something", reason=""):
    return Heard(time_ns, Transcript(text, 0.9, True, time_ns), intent, reason)


def forward(time_ns=0):
    return heard(Move(Direction.FORWARD), time_ns, "robot forward")


def resume(time_ns=0):
    return heard(Resume(), time_ns, "robot resume")


def stop(time_ns=0, reason="stop heard"):
    return VoiceHalt(time_ns, reason, Transcript("stop", 0.3, False, time_ns))


def fault(time_ns=0, reason="recognition 300 ms behind the microphone", halted=True):
    return VoiceFault(time_ns, reason, halted)


@pytest.fixture(params=[50 * MS, 100 * MS], ids=["50 ms", "100 ms"])
def period(request):
    return request.param


class Ticks:
    """A source ticked by hand, ``period_ns`` apart from 0; the drive's latch follows the outputs
    (a halt sets it, a resume ends it) unless ``halted`` says what it reads. While ``listening``, a
    frame that ended at the tick's time is heard before each tick, as a listener keeping up posts."""

    def __init__(self, period_ns, **kwargs):
        self.source = VoiceSource(SETTINGS, **kwargs)
        self.period_ns = period_ns
        self.now = 0
        self.halted = False
        self.listening = True

    def tick(self, *events, halted=None):
        if halted is not None:
            self.halted = halted
        heartbeat = (Listened(self.now),) if self.listening else ()
        sensors = Sensors(drive_halted=self.halted, events=events + heartbeat)
        outputs = self.source.step(self.now, sensors)
        if outputs.halt:
            self.halted = True
        elif outputs.resume:
            self.halted = False
        self.now += self.period_ns
        return outputs

    def records(self):
        """``(action, reason)`` of each record, and forget them."""
        found = [(event.action, event.reason) for event in self.source.events]
        self.source.events.clear()
        return found


def asks(outputs):
    """What a tick asked for, in short."""
    return (outputs.halt, outputs.resume, outputs.command)


# --- The fold: one request a tick, a stop winning whatever the order ------------------------------


def test_a_stop_and_a_resume_in_one_tick_halt_and_the_resume_is_ignored(period):
    ticks = Ticks(period)
    assert asks(ticks.tick(stop(), resume(), halted=True)) == (True, False, None)
    assert ticks.records() == [(Action.HALT, "stop heard"), (Action.IGNORE, SAME_TICK)]


def test_a_stop_and_a_move_in_one_tick_halt_and_the_move_is_ignored(period):
    ticks = Ticks(period)
    assert asks(ticks.tick(stop(), forward())) == (True, False, None)
    assert ticks.records() == [(Action.HALT, "stop heard"), (Action.IGNORE, SAME_TICK)]


def test_a_move_then_a_stop_in_one_tick_halt_and_start_no_lease(period):
    ticks = Ticks(period)
    assert asks(ticks.tick(forward(), stop())) == (True, False, None)
    assert ticks.records() == [(Action.IGNORE, SAME_TICK), (Action.HALT, "stop heard")]
    assert asks(ticks.tick(resume())) == (False, True, None), "no lease survived the stop"


def test_a_resume_a_move_and_a_stop_in_one_tick_halt_only(period):
    ticks = Ticks(period)
    outputs = ticks.tick(resume(), forward(), stop(), halted=True)
    assert asks(outputs) == (True, False, None)


def test_a_resume_then_a_move_in_one_tick_resume_and_drive(period):
    ticks = Ticks(period)
    assert asks(ticks.tick(resume(), forward(), halted=True)) == (False, True, FORWARD)
    assert ticks.records() == [(Action.RESUME, "asked"), (Action.MOVE, "forward for 3 s")]


def test_a_stop_asks_for_a_halt_even_when_the_drive_is_already_halted(period):
    # The listener halted the drive itself before the tick: the arbiter holds the stop as voice's
    # only if voice asks for it.
    ticks = Ticks(period)
    assert ticks.tick(stop(), halted=True).halt


def test_a_run_of_stops_while_halted_is_recorded_once_and_again_after_the_drive_ran(period):
    ticks = Ticks(period)
    for _ in range(5):
        assert ticks.tick(stop(), halted=True).halt, "every stop is asked for"
    assert ticks.records() == [(Action.HALT, "stop heard")]
    ticks.tick(halted=False)
    ticks.tick(stop(), halted=True)
    assert ticks.records() == [(Action.HALT, "stop heard")], "a new run of halts"


def test_a_stop_while_another_source_halted_the_drive_is_recorded(period):
    # Voice had recorded no halt in this run: its stop is a hold of its own now.
    ticks = Ticks(period)
    ticks.tick(halted=True)
    ticks.tick(stop())
    assert ticks.records() == [(Action.HALT, "stop heard")]


# --- Resumes and moves ----------------------------------------------------------------------------


def test_a_resume_while_running_is_ignored_and_not_asked(period):
    ticks = Ticks(period)
    assert asks(ticks.tick(resume())) == (False, False, None)
    assert ticks.records() == [(Action.IGNORE, "not halted")]


def test_a_move_while_halted_is_ignored_with_how_to_resume(period):
    ticks = Ticks(period)
    assert asks(ticks.tick(forward(), halted=True)) == (False, False, None)
    assert ticks.records() == [(Action.IGNORE, 'halted: say "robot resume" first')]


@pytest.mark.parametrize(
    ("direction", "command", "lease_ns"),
    [
        (Direction.FORWARD, (SETTINGS.forward_speed, 0.0), SETTINGS.move_lease_ns),
        (Direction.BACK, (-SETTINGS.forward_speed, 0.0), SETTINGS.move_lease_ns),
        (Direction.LEFT, (0.0, SETTINGS.turn_rate), SETTINGS.turn_lease_ns),
        (Direction.RIGHT, (0.0, -SETTINGS.turn_rate), SETTINGS.turn_lease_ns),
    ],
)
def test_a_lease_asks_every_tick_until_it_ends_then_falls_silent(
    period, direction, command, lease_ns
):
    ticks = Ticks(period)
    commands = [ticks.tick(heard(Move(direction))).command]
    while ticks.now <= lease_ns:
        commands.append(ticks.tick().command)
    driven = lease_ns // period
    assert commands[:driven] == [command] * driven, "from the tick it was heard, every tick"
    assert commands[driven:] == [None], "silent from the tick the lease ends"
    assert ticks.records() == [
        (Action.MOVE, f"{direction.value} for {lease_ns / 1e9:g} s"),
        (Action.LEASE_END, "lease over"),
    ]
    assert ticks.source.events == []


def test_a_lease_end_is_recorded_at_the_ticks_time(period):
    ticks = Ticks(period)
    ticks.tick(forward())
    while ticks.source.events[-1].action != Action.LEASE_END:
        ticks.tick()
        assert ticks.now <= SETTINGS.move_lease_ns + ticks.period_ns
    assert ticks.source.events[-1].time_ns == SETTINGS.move_lease_ns


def test_another_sources_halt_ends_the_lease(period):
    ticks = Ticks(period)
    ticks.tick(forward())
    assert ticks.tick(halted=True).command is None
    assert ticks.tick(halted=False).command is None, "the lease is over, not paused"
    assert ticks.records() == [(Action.MOVE, "forward for 3 s")], "ended silently"


def test_a_refused_resume_ends_its_lease_on_the_next_tick(period):
    # The arbiter refused the resume (another source's stop holds): the drive stays halted.
    ticks = Ticks(period)
    assert ticks.tick(resume(), forward(), halted=True).command == FORWARD
    assert ticks.tick(halted=True).command is None
    assert ticks.tick(halted=False).command is None


def test_a_new_move_replaces_the_lease(period):
    ticks = Ticks(period)
    ticks.tick(forward())
    turn = heard(Move(Direction.LEFT), text="robot turn left")
    assert ticks.tick(turn).command == (0.0, SETTINGS.turn_rate)


# --- A listener that falls silent ----------------------------------------------------------------


def test_a_lease_whose_listener_falls_silent_ends_at_the_first_tick_past_stale_ns_unhalted(period):
    # Not a halt: a halt asked for would hold as voice's, which the keys cannot lift, and would halt
    # the keys too when they hold the drive. Silence hands the drive on, or the arbiter sends (0, 0).
    ticks = Ticks(period)
    ticks.tick(forward(0))
    ticks.listening = False
    while ticks.now <= SETTINGS.max_lag_ns:
        assert ticks.tick().command == FORWARD, "within max_lag_ns of the last frame heard"
    ended_at = ticks.now
    assert asks(ticks.tick()) == (False, False, None)
    assert ended_at - SETTINGS.max_lag_ns <= period, "within one tick past max_lag_ns"
    lag = ended_at / MS
    assert ticks.records() == [
        (Action.MOVE, "forward for 3 s"),
        (Action.LEASE_END, f"voice not listening: recognition {lag:.0f} ms behind"),
    ]


def test_a_listener_still_silent_asks_for_nothing_and_records_nothing_again(period):
    ticks = Ticks(period)
    ticks.tick(forward(0))
    ticks.listening = False
    while ticks.now <= SETTINGS.max_lag_ns + period:
        ticks.tick()
    ticks.records()
    for _ in range(40):
        assert asks(ticks.tick()) == (False, False, None), "no halt, no loop of halts"
    assert ticks.records() == []


def test_a_listener_that_keeps_up_keeps_the_lease(period):
    ticks = Ticks(period)
    ticks.tick(forward(0))
    ticks.listening = False
    for _ in range(10):
        assert ticks.tick(Listened(ticks.now - SETTINGS.max_lag_ns)).command == FORWARD


def test_with_no_lease_a_silent_listener_asks_for_nothing(period):
    ticks = Ticks(period)
    ticks.tick()
    ticks.listening = False
    for _ in range(10):
        assert asks(ticks.tick()) == (False, False, None)


def test_the_staleness_clock_starts_at_the_lease_heard_before_any_frame_ends(period):
    # A move and then nothing at all, not even a frame's end: the move is the newest time.
    ticks = Ticks(period)
    ticks.listening = False
    ticks.tick(forward(0))
    while ticks.now <= SETTINGS.max_lag_ns:
        assert ticks.tick().command == FORWARD
    assert asks(ticks.tick()) == (False, False, None), "past max_lag_ns after the move was heard"


def test_the_newest_time_heard_counts_even_when_an_older_one_comes_after_it(period):
    # A transcript is heard after its frame's recognition; the frame's end, posted after it, is older.
    ticks = Ticks(period, stale_ns=period)
    ticks.listening = False
    ticks.tick(forward(0))
    ticks.tick(heard(None, period, reason="no command"), Listened(period - 20 * MS))
    assert ticks.tick().command == FORWARD, "a period after the transcript: not stale yet"


def test_a_lease_counts_from_the_tick_that_takes_it_not_from_when_it_was_heard(period):
    ticks = Ticks(period)
    ticks.now = 1000 * MS
    ticks.tick(forward(1000 * MS - period))  # heard a period before this tick
    end = 1000 * MS + SETTINGS.move_lease_ns
    while ticks.now < end:
        assert ticks.tick().command == FORWARD
    assert ticks.tick().command is None


def test_stale_ns_is_the_sources_own_when_given(period):
    ticks = Ticks(period, stale_ns=period)
    ticks.tick(forward(0))
    ticks.listening = False
    ticks.tick()
    assert ticks.tick().command is None, "two periods after the last frame: past stale_ns"
    assert ticks.records()[-1][0] == Action.LEASE_END


@pytest.mark.parametrize("stale_ns", [0, -1, 1.5, True])
def test_a_stale_ns_that_is_not_a_positive_whole_number_is_refused(stale_ns):
    with pytest.raises(ValueError, match="stale_ns"):
        VoiceSource(stale_ns=stale_ns)


# --- The rest -------------------------------------------------------------------------------------


def test_the_lights_switch_the_sources_light_even_while_halted(period):
    ticks = Ticks(period, light="status")
    on = heard(Lights(on=True), text="robot lights on")
    off = heard(Lights(on=False), text="robot lights off")
    assert ticks.tick(on, halted=True).lights == {"status": True}
    assert ticks.tick(off).lights == {"status": False}
    assert ticks.tick().lights == {}, "a request for its tick, not state"
    assert ticks.records() == [(Action.LIGHTS, "on"), (Action.LIGHTS, "off")]


def test_lights_with_no_light_are_recorded_as_such(period):
    ticks = Ticks(period)
    assert ticks.tick(heard(Lights(on=True))).lights == {}
    assert ticks.records() == [(Action.IGNORE, "no lights")]


def test_a_stop_in_the_tick_does_not_cancel_the_lights(period):
    ticks = Ticks(period, light="status")
    outputs = ticks.tick(heard(Lights(on=True)), stop())
    assert outputs.halt and outputs.lights == {"status": True}


@pytest.mark.parametrize("reason", ["not confident enough", "no command"])
def test_a_transcript_with_no_command_is_recorded_with_its_reason(period, reason):
    ticks = Ticks(period)
    assert asks(ticks.tick(heard(None, reason=reason))) == (False, False, None)
    assert ticks.records() == [(Action.IGNORE, reason)]


def test_a_command_with_no_handler_here_is_recorded(period):
    # A Stop comes as a VoiceHalt, never as Heard; one that did is not acted on.
    ticks = Ticks(period)
    assert asks(ticks.tick(heard(Stop(), text="stop"))) == (False, False, None)
    assert ticks.records() == [(Action.IGNORE, "no handler for Stop()")]


@pytest.mark.parametrize("intent", [GoTo("dock"), Explore()], ids=["go to", "explore"])
@pytest.mark.parametrize("halted", [False, True], ids=["running", "halted"])
def test_a_task_is_handed_to_the_task_list_with_nothing_asked_of_the_arbiter(
    period, intent, halted
):
    ticks = Ticks(period)
    assert asks(ticks.tick(heard(intent), halted=halted)) == (False, False, None)
    assert ticks.records() == [(Action.TASK, "handed to the task list")]


def test_a_task_heard_with_a_stop_is_still_handed_over_the_stop_halting():
    """The task list takes it, paused under voice's stop until "robot resume" (a stop pauses a
    task, the maintainer's decision of 2026-12-24)."""
    ticks = Ticks(100 * MS)
    assert asks(ticks.tick(stop(), heard(GoTo("dock")))) == (True, False, None)
    assert ticks.records() == [
        (Action.HALT, "stop heard"),
        (Action.TASK, "handed to the task list"),
    ]


class BrokenError(OSError):
    pass


def test_a_failed_listener_ends_the_lease_and_is_recorded_not_raised_nor_asked_as_a_halt(period):
    # The listener halted the drive itself, as a failure: the keys may lift it and drive on.
    error = BrokenError("the microphone went away")
    ticks = Ticks(period)
    ticks.tick(forward(0))
    assert asks(ticks.tick(ListenFailed(error))) == (False, False, None)
    assert ticks.records() == [
        (Action.MOVE, "forward for 3 s"),
        (Action.IGNORE, f"voice not listening: {error!r}"),
    ]


def test_starting_halted_asks_for_a_halt_on_the_first_tick_only(period):
    ticks = Ticks(period, start_halted=True)
    assert asks(ticks.tick()) == (True, False, None)
    assert ticks.records() == [(Action.HALT, "not started")]
    assert asks(ticks.tick()) == (False, False, None)
    assert asks(ticks.tick(resume(), forward())) == (False, True, FORWARD)


def test_a_resume_or_move_on_the_first_tick_of_a_start_halted_source_is_ignored_as_not_started(
    period,
):
    ticks = Ticks(period, start_halted=True)
    assert asks(ticks.tick(resume(), forward())) == (True, False, None)
    assert ticks.records() == [
        (Action.HALT, "not started"),
        (Action.IGNORE, "not started"),
        (Action.IGNORE, "not started"),
    ]


def test_events_that_are_not_voices_are_ignored(period):
    ticks = Ticks(period)
    assert ticks.tick("home", 27, object()) == Outputs()
    assert ticks.source.events == []


def test_records_carry_the_listeners_time_and_what_was_heard(period):
    ticks = Ticks(period)
    ticks.now = 1000 * MS
    move = forward(980 * MS)
    ticks.tick(move, stop(990 * MS))
    ignored, halted = ticks.source.events
    assert (ignored.time_ns, ignored.transcript, ignored.intent) == (
        980 * MS,
        move.transcript,
        move.intent,
    )
    assert (halted.time_ns, halted.transcript.text) == (990 * MS, "stop")


# --- The listener's failures: halts that are not voice's to hold ---------------------------------


def test_a_failure_the_listener_halted_for_is_recorded_with_its_reason_and_not_asked_as_a_halt(
    period,
):
    # The arbiter holds the latch as the drive's, so the keys' Home lifts it.
    ticks = Ticks(period)
    outputs = ticks.tick(fault(reason="audio lost: 320 samples dropped"), halted=True)
    assert asks(outputs) == (False, False, None)
    assert ticks.records() == [(Action.HALT, "audio lost: 320 samples dropped")]


def test_a_failure_ends_the_lease_whether_or_not_it_halted(period):
    for halted in (True, False):
        ticks = Ticks(period)
        ticks.tick(forward(0))
        assert ticks.tick(fault(halted=halted)).command is None
        assert ticks.tick().command is None, "the lease is over"


def test_a_failure_the_listener_did_not_halt_for_again_is_not_recorded(period):
    ticks = Ticks(period)
    for _ in range(5):
        assert asks(ticks.tick(fault(halted=False))) == (False, False, None)
    assert ticks.records() == []


def test_a_resume_or_a_move_with_a_failure_in_its_tick_is_ignored(period):
    ticks = Ticks(period)
    outputs = ticks.tick(resume(), fault(halted=False), forward(), halted=True)
    assert asks(outputs) == (False, False, None)
    assert ticks.records() == [(Action.IGNORE, FAILING), (Action.IGNORE, FAILING)]


def test_a_spoken_stop_and_a_failure_in_one_tick_ask_for_the_halt(period):
    ticks = Ticks(period)
    outputs = ticks.tick(fault(), resume(), stop(), halted=True)
    assert asks(outputs) == (True, False, None), "the spoken stop is voice's hold"
    assert ticks.records() == [
        (Action.HALT, "recognition 300 ms behind the microphone"),
        (Action.IGNORE, SAME_TICK),
        (Action.HALT, "stop heard"),
    ], "the stop is recorded too: a hold of voice's own where the failure's was the drive's"


def test_a_spoken_stop_during_a_failure_halt_is_recorded_once(period):
    ticks = Ticks(period)
    ticks.tick(fault(), halted=True)
    for _ in range(3):
        assert ticks.tick(stop(), halted=True).halt
    assert ticks.records() == [
        (Action.HALT, "recognition 300 ms behind the microphone"),
        (Action.HALT, "stop heard"),
    ]


def test_failure_halts_while_the_drive_stays_halted_are_recorded_once(period):
    ticks = Ticks(period)
    for _ in range(3):
        assert asks(ticks.tick(fault(), halted=True)) == (False, False, None)
    assert ticks.records() == [(Action.HALT, "recognition 300 ms behind the microphone")]


def test_a_failure_halt_after_a_spoken_stop_is_not_recorded(period):
    ticks = Ticks(period)
    ticks.tick(stop(), halted=True)
    ticks.tick(fault(), halted=True)
    assert ticks.records() == [(Action.HALT, "stop heard")], "the drive stayed halted"
