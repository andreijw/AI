"""rl_hardware.runtime: the step contract and its two runners, on a bundle of fakes.

Both runners share one loop: :func:`run_virtual` waits by advancing a world on a virtual clock, and
:func:`run_robot` by sleeping on a clock, inside the motor signals' handlers. Given a
:class:`VirtualClock`, ``run_robot`` runs in virtual time too, so every rule here is tested in one
thread, without waiting.
"""

import contextlib
import signal
import threading

import numpy as np
import pytest

from rl_hardware.audio.fake_speaker import FakeSpeaker
from rl_hardware.fake_range_finder import FakeRangeFinder
from rl_hardware.gpio import GpioError
from rl_hardware.led import Pattern
from rl_hardware.motors import MotorError
from rl_hardware.perception import Detection
from rl_hardware.range_finder import Reading, Status
from rl_hardware.runtime import (
    HardwareBundle,
    Inbox,
    Outputs,
    Overrun,
    RunParams,
    next_deadline,
    run_robot,
    run_virtual,
)
from rl_hardware.runtime.arbiter import ArbiterStep, Priority, decision_line
from tests.helpers import heeded, needs_posix_signals
from tests.runtime_helpers import (
    MS,
    PERIOD_NS,
    ClockWorld,
    HungDrive,
    InterruptedDrive,
    RecordingActuator,
    RecordingLight,
    RecordingStep,
    ScriptedReader,
    SpyDrive,
    StoppableActuator,
    TickedActuator,
    clip,
    ticking_drive,
    travel,
)

PARAMS = RunParams(period_ns=PERIOD_NS)
FORWARD = (0.3, 0.0)
RUNNERS = ("virtual", "robot")


def run(runner, step, bundle, world, **kwargs):
    """Run ``step`` on ``bundle`` with the runner named, on ``world``'s virtual clock."""
    if runner == "virtual":
        return run_virtual(step, bundle, world, PARAMS, **kwargs)
    return run_robot(step, bundle, PARAMS, clock=world.clock, **kwargs)


def ticks(count):
    return count * PERIOD_NS


# --- The contract on fakes -----------------------------------------------------------------------


@pytest.mark.parametrize("runner", RUNNERS)
def test_one_step_runs_unchanged_on_a_bundle_of_fakes_under_both_runners(runner):
    world = ClockWorld()
    scans = [np.full(4, 1.0 + k) for k in range(5)]
    with ticking_drive(world.clock) as drive:
        bundle = HardwareBundle(
            drive=drive,
            lidar=ScriptedReader(scans),
            encoders=ScriptedReader([travel(0.01 * k, 0.02 * k) for k in range(5)]),
        )
        speeds = []

        def respond(index, now_ns, sensors):
            speeds.append(drive.speeds)  # what the last tick's command has done by now
            return Outputs(command=FORWARD)

        step = RecordingStep(respond)
        report = run(runner, step, bundle, world, max_ns=ticks(5))
    assert step.times == [ticks(k) for k in range(5)], "one step a period, on the period's grid"
    for k, (_, sensors) in enumerate(step.seen):
        np.testing.assert_array_equal(sensors.scan, scans[k], err_msg="each tick's own scan")
        np.testing.assert_array_equal(sensors.wheel_travel, travel(0.01 * k, 0.02 * k))
    assert speeds[0] == (0.0, 0.0) and speeds[-1] == (0.3, 0.3), "the command drives the wheels"
    assert report.ticks == 5 and report.overruns == 0
    assert drive.halted, "the run should leave the drive halted"


def test_both_runners_give_a_step_the_same_times_and_sensors():
    seen = {}
    for runner in RUNNERS:
        world = ClockWorld()
        with ticking_drive(world.clock) as drive:
            bundle = HardwareBundle(
                drive=drive, encoders=ScriptedReader([travel(k, k) for k in range(4)])
            )
            step = RecordingStep(lambda index, now_ns, sensors: Outputs(command=FORWARD))
            run(runner, step, bundle, world, max_ns=ticks(4))
        seen[runner] = [(now, s.wheel_travel.tolist(), s.drive_halted) for now, s in step.seen]
    assert seen["virtual"] == seen["robot"], "the step should not know which runner runs it"


@pytest.mark.parametrize("runner", RUNNERS)
def test_each_detectors_new_results_reach_the_step_under_its_name(runner):
    world = ClockWorld()
    person = Detection("person", 0.1, 1.5, 0)
    camera = ScriptedReader([(person,), None, ()])
    bundle = HardwareBundle(drive=SpyDrive(), detectors={"camera": camera})
    step = RecordingStep()
    run(runner, step, bundle, world, max_ns=ticks(4))
    assert [dict(sensors.detections) for _, sensors in step.seen] == [
        {"camera": (person,)},
        {},  # no new frame: the name is left out
        {"camera": ()},  # a frame with nothing in it
        {},
    ]
    assert camera.reads == 4, "every detector is read once a tick"


def test_a_bundle_without_detectors_gives_none():
    world = ClockWorld()
    step = RecordingStep()
    run_virtual(step, HardwareBundle(drive=SpyDrive()), world, PARAMS, max_ns=ticks(1))
    assert step.seen[0][1].detections == {}


# --- Time ----------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("due", "now", "expected"),
    [
        (0, 0, (100, 0)),  # a tick that took no time: the next one a period on
        (0, 40, (100, 0)),
        (0, 100, (100, 0)),  # ended on the next deadline: on time, run it now
        (0, 101, (200, 1)),  # one deadline missed: skipped, the phase kept
        (0, 250, (300, 2)),
        (1000, 1350, (1400, 3)),
    ],
)
def test_deadlines_keep_their_phase_after_a_stall(due, now, expected):
    assert next_deadline(due, 100, now) == expected


def test_a_step_that_overruns_is_reported_and_the_next_step_is_not_run_twice():
    world = ClockWorld()

    def respond(index, now_ns, sensors):
        if index == 1:
            world.clock.sleep_ns(PERIOD_NS * 3 // 2)  # a step that takes 150 ms
        return Outputs()

    step = RecordingStep(respond)
    overruns = []
    report = run_virtual(
        step,
        HardwareBundle(drive=SpyDrive()),
        world,
        PARAMS,
        max_ns=ticks(5),
        on_overrun=overruns.append,
    )
    assert step.times == [0, ticks(1), ticks(3), ticks(4)], (
        "the deadline at 200 ms passed during the slow step: skipped, not run late or twice"
    )
    assert overruns == [Overrun(tick_ns=ticks(1), took_ns=150 * MS, missed=1)]
    assert report.overruns == 1 and report.worst_tick_ns == 150 * MS


def test_an_overrun_with_no_one_to_tell_is_still_counted():
    world = ClockWorld()

    def respond(index, now_ns, sensors):
        if index == 0:
            world.clock.sleep_ns(2 * PERIOD_NS)
        return Outputs()

    report = run_virtual(
        RecordingStep(respond), HardwareBundle(drive=SpyDrive()), world, PARAMS, max_ns=ticks(4)
    )
    assert report.overruns == 1 and report.ticks == 3, "ticks at 0, then 200 and 300 ms"


def test_the_robot_runner_reports_an_overrun_on_stderr(capsys):
    world = ClockWorld()

    def respond(index, now_ns, sensors):
        world.clock.sleep_ns(2 * PERIOD_NS) if index == 0 else None
        return Outputs()

    run_robot(
        RecordingStep(respond),
        HardwareBundle(drive=SpyDrive()),
        PARAMS,
        clock=world.clock,
        max_ns=ticks(3),
    )
    assert "overran" in capsys.readouterr().err, "an overrun on the robot should be printed"


def test_now_ns_is_taken_before_the_blocking_sonar_read():
    """A sonar's measure waits on the clock (30 ms here): the step's time is the tick's start, the
    time the reading was taken, not the time it returned."""
    world = ClockWorld()
    sonar = FakeRangeFinder(
        [1.0, 1.5, 2.0], min_range=0.02, max_range=4.0, clock=world.clock, period_ns=30 * MS
    )
    step = RecordingStep()
    run_virtual(
        step,
        HardwareBundle(drive=SpyDrive(), range_finders={"front": sonar}),
        world,
        PARAMS,
        max_ns=ticks(3),
    )
    assert step.times == [0, ticks(1), ticks(2)]
    assert [s.ranges["front"].timestamp_ns for _, s in step.seen] == step.times


def test_run_params_refuse_a_period_that_is_not_a_positive_whole_number():
    for period in (0, -1, 1.5):
        with pytest.raises(ValueError, match="period_ns"):
            RunParams(period_ns=period)


# --- Sensors -------------------------------------------------------------------------------------


def test_a_sensor_with_no_new_reading_reads_none():
    world = ClockWorld()
    scan = np.ones(3)
    step = RecordingStep()
    lidar = ScriptedReader([scan, None, scan * 2])
    run_virtual(step, HardwareBundle(drive=SpyDrive(), lidar=lidar), world, PARAMS, max_ns=ticks(3))
    scans = [s.scan for _, s in step.seen]
    assert scans[1] is None, "a tick with no new scan should give the step None"
    np.testing.assert_array_equal(scans[2], scan * 2)


def test_an_absent_sensor_reads_none_every_tick():
    world = ClockWorld()
    step = RecordingStep()
    run_virtual(step, HardwareBundle(drive=SpyDrive()), world, PARAMS, max_ns=ticks(3))
    for _, sensors in step.seen:
        assert sensors.scan is None and sensors.wheel_travel is None and dict(sensors.ranges) == {}
        assert sensors.events == ()


def test_range_finders_are_read_one_per_tick_in_turn():
    """Sonars fired together hear each other's echoes: one a tick, in turn."""
    world = ClockWorld()
    finders = {
        name: FakeRangeFinder([1.0, 2.0], min_range=0.02, max_range=4.0)
        for name in ("left", "front", "right")
    }
    step = RecordingStep()
    run_virtual(
        step,
        HardwareBundle(drive=SpyDrive(), range_finders=finders),
        world,
        PARAMS,
        max_ns=ticks(5),
    )
    assert [list(s.ranges) for _, s in step.seen] == [
        ["left"],
        ["front"],
        ["right"],
        ["left"],
        ["front"],
    ]


# --- Outputs -------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("outputs", "expected"),
    [
        (Outputs(halt=True, resume=True, command=FORWARD), [("halt",), ("command", 0.3, 0.0)]),
        (Outputs(resume=True, command=FORWARD), [("resume",), ("command", 0.3, 0.0)]),
        (Outputs(halt=True), [("halt",)]),
        (Outputs(), []),
    ],
    ids=["halt-wins-over-resume", "resume-then-command", "halt", "nothing"],
)
def test_outputs_reach_the_drive_halt_then_resume_then_command(outputs, expected):
    drive = SpyDrive()
    run_virtual(
        RecordingStep(lambda *_: outputs),
        HardwareBundle(drive=drive),
        ClockWorld(),
        PARAMS,
        max_ns=ticks(1),
    )
    assert drive.calls == [*expected, ("halt",)], "the tick's outputs, then the run's own halt"


def test_resume_then_command_moves_a_halted_drive():
    world = ClockWorld()
    with ticking_drive(world.clock) as drive:
        drive.halt()
        moving = []

        def respond(index, now_ns, sensors):
            moving.append(drive.speeds != (0.0, 0.0))
            return Outputs(resume=sensors.drive_halted, command=FORWARD)

        step = RecordingStep(respond)
        run_virtual(step, HardwareBundle(drive=drive), world, PARAMS, max_ns=ticks(3))
    assert [s.drive_halted for _, s in step.seen] == [True, False, False]
    assert moving == [False, True, True], "after the resume the command should drive the wheels"


def test_a_run_that_starts_halted_stays_halted_and_the_step_sees_it():
    world = ClockWorld()
    with ticking_drive(world.clock) as drive:
        drive.halt()
        moving = []

        def respond(index, now_ns, sensors):
            moving.append(drive.speeds != (0.0, 0.0))
            return Outputs(command=FORWARD)

        step = RecordingStep(respond)
        run_virtual(step, HardwareBundle(drive=drive), world, PARAMS, max_ns=ticks(3))
    assert [s.drive_halted for _, s in step.seen] == [True, True, True]
    assert moving == [False, False, False], "a command never releases a halt; only a resume does"


def test_an_output_for_an_actuator_the_bundle_lacks_is_dropped_counted_and_warned_once():
    turret = RecordingActuator()
    step = RecordingStep(
        lambda *_: Outputs(lights={"beacon": True}, actuators={"turret": 1.0, "pan": 0.5})
    )
    bundle = HardwareBundle(drive=SpyDrive(), actuators={"turret": turret})
    with pytest.warns(RuntimeWarning) as warned:
        report = run_virtual(step, bundle, ClockWorld(), PARAMS, max_ns=ticks(3))
    assert turret.values == [1.0, 1.0, 1.0], "the actuator the bundle has gets every value"
    assert dict(report.dropped) == {"light:beacon": 3, "actuator:pan": 3}
    messages = sorted(str(w.message) for w in warned)
    assert len(messages) == 2, f"one warning per missing name, not per tick: {messages}"
    assert "'beacon'" in messages[1] and "'pan'" in messages[0]
    assert {w.filename for w in warned} == {__file__}, "the warning points at the run's caller"


def test_every_ticked_actuator_is_ticked_with_the_ticks_time():
    player = TickedActuator()
    plain = RecordingActuator()
    run_virtual(
        RecordingStep(),
        HardwareBundle(drive=SpyDrive(), actuators={"speaker": player, "pan": plain}),
        ClockWorld(),
        PARAMS,
        max_ns=ticks(3),
    )
    assert player.ticks == [0, ticks(1), ticks(2)], "an actuator with a tick advances every tick"
    assert player.values == [] and plain.values == [], "and gets no value unless one is output"


# --- Events --------------------------------------------------------------------------------------


def test_an_inbox_hands_out_every_event_once_in_the_order_each_thread_posted_them():
    """A smoke test: under the GIL a list's append and swap rarely interleave badly, so it would
    likely pass without the inbox's lock too. It checks the order and the count, not the lock."""
    inbox = Inbox()
    count, posters = 1000, 4

    def post(source):
        for k in range(count):
            inbox.post((source, k))

    threads = [threading.Thread(target=post, args=(source,)) for source in range(posters)]
    drained = []
    for thread in threads:
        thread.start()
    while any(thread.is_alive() for thread in threads):
        drained.extend(inbox.drain())
    for thread in threads:
        thread.join()
    drained.extend(inbox.drain())
    assert len(drained) == count * posters, "every event once"
    for source in range(posters):
        assert [k for s, k in drained if s == source] == list(range(count)), (
            "in each poster's order"
        )
    assert inbox.drain() == ()


def test_events_posted_from_another_thread_reach_the_step_once_in_order():
    inbox = Inbox()
    count = 200
    collected = []

    def respond(index, now_ns, sensors):
        collected.extend(sensors.events)
        return Outputs()

    poster = threading.Thread(target=lambda: [inbox.post(k) for k in range(count)])
    poster.start()
    try:
        run_virtual(
            RecordingStep(respond),
            HardwareBundle(drive=SpyDrive()),
            ClockWorld(),
            PARAMS,
            inbox=inbox,
            until=lambda: len(collected) >= count,
            max_ns=ticks(1_000_000),  # a guard: the run ends when every event is in
        )
    finally:
        poster.join()
    assert collected == list(range(count))


# --- A stop from another thread: the latch before the inbox ---------------------------------------
#
# A source that must not wait for a tick (voice) posts its stop to the inbox and then halts the drive
# itself. The runner reads the latch after the sensors and drains the inbox last, so a halt it sees
# always comes with its stop: a resume on that tick cannot lift it as a halt nobody ordered.

VOICE_STOP = "voice stop"
HOME = "home"


class LoggingDrive(SpyDrive):
    """A spy drive that logs each read of its latch in ``log``, and runs ``on_read`` once, just after
    the read numbered ``at`` (counted from 1), as another thread would act then."""

    def __init__(self, log, at=None, on_read=None):
        super().__init__()
        self._log, self._at, self._on_read, self._reads = log, at, on_read, 0
        self._latch = False

    @property
    def halted(self):
        value = self._latch
        self._reads += 1
        self._log.append("latch")
        if self._reads == self._at:
            self._on_read()
        return value

    @halted.setter
    def halted(self, value):
        self._latch = value


class LoggingInbox(Inbox):
    def __init__(self, log):
        super().__init__()
        self._log = log

    def drain(self):
        self._log.append("drain")
        return super().drain()


class HookedFinder:
    """A range finder that logs each measurement and runs ``on_measure`` during the one numbered
    ``at``, as another thread would act while a sonar is being read."""

    def __init__(self, log, at=None, on_measure=None):
        self._log, self._at, self._on_measure, self._count = log, at, on_measure, 0

    def measure(self):
        self._count += 1
        self._log.append("finder")
        if self._count == self._at:
            self._on_measure()
        return Reading(1.0, None, Status.OK, self._count, "hooked")


class Asks:
    """A source that asks for ``command`` every tick, a halt when it sees ``stop_on`` among the
    events and a resume when it sees ``resume_on``."""

    def __init__(self, command=None, *, stop_on=None, resume_on=None):
        self._command, self._stop_on, self._resume_on = command, stop_on, resume_on

    def step(self, now_ns, sensors):
        return Outputs(
            command=self._command,
            halt=self._stop_on in sensors.events,
            resume=self._resume_on in sensors.events,
        )


def run_shared(drive, inbox, finder=None):
    """Keys, voice and an explorer at 0.2 m/s on ``drive``, five ticks; keys' Home is posted before
    tick 3. Returns the arbiter's decisions as lines without their times."""
    step = ArbiterStep(
        {
            "keys": (Priority.USER, Asks(resume_on=HOME)),
            "voice": (Priority.USER, Asks(stop_on=VOICE_STOP)),
            "explore": (Priority.AUTONOMY, Asks((0.2, 0.0))),
        }
    )
    world = ClockWorld()
    world.clock.schedule(ticks(2) - 1, lambda: inbox.post(HOME))
    bundle = HardwareBundle(drive=drive, range_finders={} if finder is None else {"s": finder})
    run_virtual(step, bundle, world, PARAMS, inbox=inbox, max_ns=ticks(5))
    return [decision_line(d).split("s  ", 1)[1] for d in step.arbiter.decisions()]


class LoggingReader:
    """An encoder or a lidar that logs each read under ``name`` and has nothing new."""

    def __init__(self, name, log):
        self._name, self._log = name, log

    def read(self):
        self._log.append(self._name)


@pytest.mark.parametrize("runner", RUNNERS)
def test_the_latch_is_read_after_the_sensors_and_the_inbox_drained_last(runner):
    log = []
    bundle = HardwareBundle(
        drive=LoggingDrive(log),
        encoders=LoggingReader("encoders", log),
        lidar=LoggingReader("lidar", log),
        range_finders={"s": HookedFinder(log)},
    )
    run(runner, RecordingStep(), bundle, ClockWorld(), inbox=LoggingInbox(log), max_ns=ticks(2))
    assert log == ["encoders", "lidar", "finder", "latch", "drain"] * 2


def test_a_stop_posted_and_halted_during_a_sonar_read_comes_with_its_halt():
    log = []
    drive = LoggingDrive(log)
    inbox = Inbox()

    def voice_stops():  # post first, then the direct halt, as the contract asks
        inbox.post(VOICE_STOP)
        drive.halt()

    lines = run_shared(drive, inbox, HookedFinder(log, at=3, on_measure=voice_stops))
    assert lines == [
        "explore drive accepted: took the drive",
        "voice stop accepted: halted",
        "explore drive ended: stopped by voice",
        "keys resume refused: a stop in the same tick wins",
        "explore drive refused: a stop in the same tick wins",
        "explore drive refused: halted",
    ]
    after = drive.calls[drive.calls.index(("halt",)) :]
    assert ("resume",) not in after, "keys' Home did not lift voice's stop"
    assert all(call == ("halt",) for call in after), "nothing drove after the spoken stop"


def test_a_stop_posted_and_halted_between_the_latch_and_the_drain_holds_from_its_event():
    log = []
    inbox = Inbox()

    def voice_stops():
        inbox.post(VOICE_STOP)
        drive.halt()

    # The runner's latch read on tick 2 (the drive reads none of its own): voice acts just after it.
    drive = LoggingDrive(log, at=2, on_read=voice_stops)
    lines = run_shared(drive, inbox)
    assert lines == [
        "explore drive accepted: took the drive",
        "voice stop accepted: halted",
        "explore drive ended: stopped by voice",
        "explore drive refused: a stop in the same tick wins",
        "keys resume refused: held by voice (user)",
        "explore drive refused: halted",
    ], "the stop came from its event on the tick the latch missed it, and holds as voice's"
    assert ("resume",) not in drive.calls


# --- Ending --------------------------------------------------------------------------------------


class StepError(Exception):
    pass


ENDINGS = {
    "until": (None, None),
    "error": (StepError("a step failed"), StepError),
    "interrupt": (KeyboardInterrupt(), KeyboardInterrupt),
}


@pytest.mark.parametrize("runner", RUNNERS)
@pytest.mark.parametrize("ending", ENDINGS)
def test_the_drive_is_halted_after_the_run_ends_however_it_ends(runner, ending):
    error, expected = ENDINGS[ending]
    world = ClockWorld()
    with ticking_drive(world.clock) as drive:

        def respond(index, now_ns, sensors):
            if index == 2 and error is not None:
                raise error
            return Outputs(command=FORWARD)

        step = RecordingStep(respond)
        if expected is None:
            run(runner, step, HardwareBundle(drive=drive), world, until=lambda: len(step.seen) == 3)
        else:
            with pytest.raises(expected):
                run(runner, step, HardwareBundle(drive=drive), world, max_ns=ticks(10))
        assert drive.halted, f"a run ended by {ending} should leave the drive halted"
        assert drive.duties == (0.0, 0.0), "and the motors at 0"


@pytest.mark.parametrize("runner", RUNNERS)
def test_a_failing_halt_does_not_mask_the_steps_error(runner):
    def respond(index, now_ns, sensors):
        raise StepError("the step's own error")

    with pytest.raises(StepError, match="the step's own error") as raised:
        run(
            runner,
            RecordingStep(respond),
            HardwareBundle(drive=HungDrive()),
            ClockWorld(),
            max_ns=ticks(10),
        )
    notes = "\n".join(getattr(raised.value, "__notes__", []))
    assert "MotorError" in notes and "hung" in notes, "the halt's failure should be noted on it"


@pytest.mark.parametrize("runner", RUNNERS)
def test_a_failing_halt_after_a_clean_run_is_raised(runner):
    drive = HungDrive()
    with pytest.raises(MotorError, match="hung"):
        run(runner, RecordingStep(), HardwareBundle(drive=drive), ClockWorld(), max_ns=ticks(2))
    assert drive.halted, "the latch is set even when the write hangs"


LIT = Pattern(((True, PERIOD_NS),))  # lit for ever


class BrokenLight(RecordingLight):
    """A light whose line fails when it is darkened."""

    def off(self):
        raise OSError("the LED's line is gone")


@pytest.mark.parametrize("runner", RUNNERS)
@pytest.mark.parametrize("ending", ENDINGS)
def test_the_lights_go_dark_after_the_run_ends_however_it_ends(runner, ending):
    error, expected = ENDINGS[ending]
    world = ClockWorld()
    lights = {name: RecordingLight(world.clock) for name in ("power", "warning")}

    def respond(index, now_ns, sensors):
        if index == 2 and error is not None:
            raise error
        return Outputs(lights={"power": LIT, "warning": True} if index == 0 else {})

    step = RecordingStep(respond)
    bundle = HardwareBundle(drive=SpyDrive(), lights=lights)
    if expected is None:
        run(runner, step, bundle, world, until=lambda: len(step.seen) == 3)
    else:
        with pytest.raises(expected):
            run(runner, step, bundle, world, max_ns=ticks(10))
    for name, light in lights.items():
        assert light.writes[0] == (0, True), f"{name} was lit by the run"
        assert light.writes[-1][1] is False, f"a run ended by {ending} should leave {name} dark"


@pytest.mark.parametrize("runner", RUNNERS)
def test_a_light_that_fails_to_go_dark_masks_neither_the_steps_error_nor_the_halt(runner):
    world = ClockWorld()
    drive = SpyDrive()
    light = BrokenLight(world.clock)

    def respond(index, now_ns, sensors):
        if index == 1:
            raise StepError("the step's own error")
        return Outputs(lights={"led": True})

    with pytest.raises(StepError, match="the step's own error") as raised:
        run(
            runner,
            RecordingStep(respond),
            HardwareBundle(drive=drive, lights={"led": light}),
            world,
            max_ns=ticks(10),
        )
    assert drive.calls[-1] == ("halt",), "the drive is halted before the lights go dark"
    notes = "\n".join(getattr(raised.value, "__notes__", []))
    assert "OSError" in notes and "line is gone" in notes, "the light's failure is noted on it"


@pytest.mark.parametrize("runner", RUNNERS)
def test_a_light_that_fails_to_go_dark_after_a_clean_run_is_raised_after_the_halt(runner):
    world = ClockWorld()
    drive = SpyDrive()
    light = BrokenLight(world.clock)
    step = RecordingStep(lambda *_: Outputs(lights={"led": True}))
    with pytest.raises(OSError, match="line is gone"):
        run(
            runner, step, HardwareBundle(drive=drive, lights={"led": light}), world, max_ns=ticks(2)
        )
    assert drive.calls[-1] == ("halt",), "the drive is halted however the lights fail"


@pytest.mark.parametrize("runner", RUNNERS)
def test_after_a_clean_run_a_failing_halt_is_raised_with_the_lights_failure_noted(runner):
    world = ClockWorld()
    light = BrokenLight(world.clock)
    step = RecordingStep(lambda *_: Outputs(lights={"led": True}))
    bundle = HardwareBundle(drive=HungDrive(), lights={"led": light})
    with pytest.raises(MotorError, match="hung") as raised:
        run(runner, step, bundle, world, max_ns=ticks(1))
    notes = "\n".join(getattr(raised.value, "__notes__", []))
    assert "line is gone" in notes, "the light's failure after the halt's is noted on it"


@pytest.mark.parametrize("runner", RUNNERS)
@pytest.mark.parametrize("ending", ["until", "max_ns"])
def test_a_run_ends_with_the_tick_that_meets_its_end_without_waiting_another_period(runner, ending):
    world = ClockWorld()
    step = RecordingStep()
    limit = {"until": lambda: len(step.seen) == 3} if ending == "until" else {"max_ns": ticks(3)}
    run(runner, step, HardwareBundle(drive=SpyDrive()), world, **limit)
    assert step.times == [0, ticks(1), ticks(2)]
    assert world.clock.now_ns() == ticks(2), (
        "the drive is halted when the last tick ends, not a period later"
    )


@pytest.mark.parametrize("runner", RUNNERS)
@pytest.mark.parametrize("ending", ENDINGS)
def test_ctrl_c_during_the_halt_still_darkens_the_lights_and_is_raised(runner, ending):
    error, _ = ENDINGS[ending]
    world = ClockWorld()
    drive, light = InterruptedDrive(), RecordingLight(world.clock)

    def respond(index, now_ns, sensors):
        if index == 1 and error is not None:
            raise error
        return Outputs(lights={"led": True})

    step = RecordingStep(respond)
    bundle = HardwareBundle(drive=drive, lights={"led": light})
    with pytest.raises(KeyboardInterrupt) as raised:
        run(runner, step, bundle, world, until=lambda: len(step.seen) == 2, max_ns=ticks(10))
    assert drive.halted, "the halt latched"
    assert light.writes[-1][1] is False, "an interrupted halt still leaves the light dark"
    if isinstance(error, StepError):
        notes = "\n".join(getattr(raised.value, "__notes__", []))
        assert "a step failed" in notes, "the step's error is noted on the interrupt"


@pytest.mark.parametrize("runner", RUNNERS)
def test_the_lights_go_dark_after_the_run_even_if_something_else_lit_them(runner):
    world = ClockWorld()
    light = RecordingLight(world.clock)

    def respond(index, now_ns, sensors):
        if index == 0:
            return Outputs(lights={"led": False})
        light.on()  # behind the runner's back
        return Outputs()

    step = RecordingStep(respond)
    bundle = HardwareBundle(drive=SpyDrive(), lights={"led": light})
    run(runner, step, bundle, world, max_ns=ticks(2))
    assert light.writes[-2:] == [(ticks(1), True), (ticks(1), False)], "it is dark after the run"


class HaltLoggingDrive(SpyDrive):
    """A drive that writes its halts to ``log``, shared with the robot's other parts."""

    def __init__(self, log):
        super().__init__()
        self._log = log

    def halt(self):
        self._log.append(("drive", "halt"))
        return super().halt()


class BrokenActuator(StoppableActuator):
    """An actuator whose stop fails with ``error``, once it has been asked to."""

    def __init__(self, log, name, error):
        super().__init__(log, name)
        self._error = error

    def stop(self):
        super().stop()
        raise self._error


@pytest.mark.parametrize("runner", RUNNERS)
@pytest.mark.parametrize("ending", [*ENDINGS, "max_ns"])
def test_an_actuator_that_can_stop_is_stopped_once_after_the_halt_however_the_run_ends(
    runner, ending
):
    error, expected = ENDINGS.get(ending, (None, None))
    log = []

    def respond(index, now_ns, sensors):
        if index == 2 and error is not None:
            raise error
        return Outputs(actuators={"pan": 0.5})

    step = RecordingStep(respond)
    bundle = HardwareBundle(drive=HaltLoggingDrive(log), actuators={"pan": StoppableActuator(log)})
    limits = {"max_ns": ticks(3)}
    if ending == "until":
        limits = {"until": lambda: len(step.seen) == 3}
    with contextlib.nullcontext() if expected is None else pytest.raises(expected):
        run(runner, step, bundle, ClockWorld(), **limits)
    ran = 3 if expected is None else 2  # the step that raises commands nothing
    assert log == [
        *[("pan", "command", 0.5), ("pan", "tick")] * ran,
        ("drive", "halt"),
        ("pan", "stop"),
    ], f"a run ended by {ending} should halt the drive, then stop the actuator, and leave it there"


@pytest.mark.parametrize("runner", RUNNERS)
def test_an_actuator_that_cannot_stop_is_left_as_last_commanded(runner):
    log = []
    plain, ticked = RecordingActuator(), TickedActuator()
    actuators = {"plain": plain, "pan": StoppableActuator(log), "ticked": ticked}
    step = RecordingStep(lambda *_: Outputs(actuators={"plain": 1.0, "ticked": 2.0}))
    run(
        runner,
        step,
        HardwareBundle(drive=SpyDrive(), actuators=actuators),
        ClockWorld(),
        max_ns=ticks(1),
    )
    assert (plain.values, ticked.values, ticked.ticks) == ([1.0], [2.0], [0]), "nothing more"
    assert log[-1] == ("pan", "stop"), "the one beside them that can stop is stopped"


@pytest.mark.parametrize("runner", RUNNERS)
@pytest.mark.parametrize("failure", [OSError, KeyboardInterrupt])
def test_an_actuator_that_fails_to_stop_keeps_neither_the_rest_from_stopping_nor_the_error_hidden(
    runner, failure
):
    world = ClockWorld()
    log = []

    class LoggingLight(RecordingLight):
        def off(self):
            super().off()
            log.append(("light", "dark"))

    class LoggingSpeaker(FakeSpeaker):
        def stop(self):
            super().stop()
            log.append(("speaker", "cut"))

    def respond(index, now_ns, sensors):
        if index == 1:
            raise StepError("the step's own error")
        return Outputs(lights={"led": True}, sound=clip())

    broken = BrokenActuator(log, "pan", failure("the pan head's line is gone"))
    bundle = HardwareBundle(
        drive=HaltLoggingDrive(log),
        actuators={"pan": broken, "tilt": StoppableActuator(log, "tilt")},
        lights={"led": LoggingLight(world.clock)},
        speaker=LoggingSpeaker(world.clock),
    )
    interrupted = failure is KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt if interrupted else StepError) as raised:
        run(runner, RecordingStep(respond), bundle, world, max_ns=ticks(10))
    stops = log[log.index(("drive", "halt")) :]
    assert stops == [
        ("drive", "halt"),
        ("pan", "stop"),
        ("tilt", "stop"),
        ("speaker", "cut"),
        ("light", "dark"),
    ], "what moves stops first, and each stops whatever the one before it did"
    notes = "\n".join(getattr(raised.value, "__notes__", []))
    other = "the step's own error" if interrupted else "line is gone"
    assert other in notes, "the other failure is noted on the one raised"


@pytest.mark.parametrize("runner", RUNNERS)
def test_the_actuators_commanded_in_a_run_are_the_ones_stopped(runner):
    # A part swapped in behind a running bundle would be one the run could not promise to stop.
    log = []
    actuators = {"pan": StoppableActuator(log)}

    def respond(index, now_ns, sensors):
        actuators["pan"] = StoppableActuator(log, "swapped in")
        return Outputs(actuators={"pan": 0.5})

    bundle = HardwareBundle(drive=SpyDrive(), actuators=actuators)
    run(runner, RecordingStep(respond), bundle, ClockWorld(), max_ns=ticks(1))
    assert log == [("pan", "command", 0.5), ("pan", "tick"), ("pan", "stop")]


@pytest.mark.parametrize("runner", RUNNERS)
def test_an_actuator_that_fails_to_stop_after_a_clean_run_is_raised(runner):
    log = []
    broken = BrokenActuator(log, "pan", OSError("the pan head's line is gone"))
    bundle = HardwareBundle(drive=HaltLoggingDrive(log), actuators={"pan": broken})
    with pytest.raises(OSError, match="line is gone"):
        run(runner, RecordingStep(), bundle, ClockWorld(), max_ns=ticks(1))


def _signal_run(name, expected):
    """Run until ``name`` arrives during the second tick; check the drive halted, the actuator
    stopped and the light dark and return what was raised."""
    world = ClockWorld()
    number = signal.Signals[name]
    drive, light = SpyDrive(), RecordingLight(world.clock)
    log = []

    def respond(index, now_ns, sensors):
        if index == 1:
            signal.raise_signal(number)
        return Outputs(command=FORWARD, lights={"led": True})

    with heeded([number]), pytest.raises(expected) as raised:
        run_robot(
            RecordingStep(respond),
            HardwareBundle(
                drive=drive, lights={"led": light}, actuators={"pan": StoppableActuator(log)}
            ),
            PARAMS,
            clock=world.clock,
            max_ns=ticks(10),  # a guard: the signal ends the run long before
        )
    assert drive.calls[-1] == ("halt",), f"{name} should leave the drive halted"
    assert log[-1] == ("pan", "stop"), "the actuator stopped"
    assert light.writes[-1][1] is False, "and the light dark"
    return raised.value


EXIT_NAMES = [
    name for name in ("SIGTERM", "SIGHUP", "SIGBREAK") if name in signal.Signals.__members__
]


@pytest.mark.parametrize("name", EXIT_NAMES)
def test_a_signal_leaves_the_drive_halted_and_the_lights_dark(name):
    """``raise_signal`` delivers a signal on every platform, Windows included."""
    assert _signal_run(name, SystemExit).code == 128 + signal.Signals[name]


def test_ctrl_c_leaves_the_drive_halted_and_the_lights_dark():
    _signal_run("SIGINT", KeyboardInterrupt)


@needs_posix_signals
def test_ctrl_z_ends_the_run_with_the_drive_halted_rather_than_suspending_it():
    _signal_run("SIGTSTP", SystemExit)


def test_the_robot_runner_refuses_to_run_off_the_main_thread():
    errors = []

    def target():
        try:
            run_robot(
                RecordingStep(), HardwareBundle(drive=SpyDrive()), PARAMS, clock=ClockWorld().clock
            )
        except GpioError as error:
            errors.append(error)

    thread = threading.Thread(target=target)
    thread.start()
    thread.join()
    assert len(errors) == 1 and "main thread" in str(errors[0])
