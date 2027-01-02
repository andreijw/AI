"""The runners: a robot's step on its hardware, once a period, on a virtual clock or the wall clock.

Both share one loop. Each tick, in order:

1. ``now_ns`` is read: the tick's start, before any sensor is read. The step's time and the overrun
   measure count from it; each range finder's :class:`~rl_hardware.range_finder.Reading` keeps its
   own stamp.
2. The encoders and the lidar are read, then **one** range finder, in turn (sonars fired together
   hear each other's echoes), then each detector (a camera's): a name whose detector has no new
   frame is left out of ``Sensors.detections``.
3. The drive's halt latch is read, and then the :class:`~rl_hardware.runtime.contract.Inbox` is
   drained into ``Sensors.events``, in that order: a source that halts the drive directly posts its
   stop first (the contract's rule), so a halt the step sees always comes with its stop, never as a
   halt nobody ordered that a resume on the same tick could lift. A halt made after the latch is read
   is seen on the next tick, its stop on this one or the next.
4. The step is called.
5. Its outputs are applied: halt, then resume (skipped when halt is set: a stop wins), then the
   command, which a halted drive ignores; lights to their :class:`PatternPlayer`, actuators by name,
   a sound or :class:`~rl_hardware.runtime.contract.Silence` to the speaker's
   :class:`~rl_hardware.runtime.sound.SoundPlayer`. A light, actuator or speaker the bundle lacks
   is dropped, counted in :attr:`RunReport.dropped` and warned about once.
6. Every pattern player, every actuator that is :class:`~rl_hardware.runtime.hardware.Ticked`, and
   the sound player are ticked with ``now_ns``. A speaker's failure does not end the run or halt
   the drive: it is counted in :attr:`RunReport.sound_failures` and warned about once.

**Time.** Ticks fall on a grid anchored at the run's start, one ``period_ns`` apart
(:func:`next_deadline`). A tick that ends after the next deadline has *overrun*: it is reported
(:class:`Overrun`), the deadlines it passed are skipped, and the next tick runs on the next deadline
still ahead, so no tick runs twice and the phase is kept, as :class:`~rl_hardware.fake_gpio.PacedClock`
and :meth:`Led.play <rl_hardware.led.Led.play>` keep theirs. On a virtual clock a step's ``dt`` is
thus a whole number of periods; on the wall clock ``now_ns`` is when the tick actually started, so
``dt`` jitters around it by however late the wait returned.

**The end.** A run ends when ``until()`` says so, when the next tick would be due ``max_ns`` or
more after its start, or on an exception, a signal included. ``until()`` is checked before every
tick and both limits after every tick, before the wait, so the run ends as the tick that met them
ends: the last command does not stand for one more period. However it ends, the drive is halted,
then every actuator that is :class:`~rl_hardware.runtime.hardware.Stoppable` is stopped (another is
left as last commanded), then the speaker's sound is cut, then every light is written dark, its
pattern ended (whatever the player last wrote: something else may have lit it). The halt's latch
stays set, so the next run starts halted and its step sees ``drive_halted``. A halt, an actuator, a
speaker or a light that fails (a hung motor write, a Ctrl-C) neither stops the rest nor hides the
error that ended the run. One exception is raised, the others added to it as notes: an interrupt or
exit (not an :class:`Exception`) first, then the run's own error, then the first failure to stop.

:func:`run_virtual` is single-threaded: it waits by advancing a :class:`VirtualWorld` (the virtual
robot), which runs the physics and the drive's ticks on the way. :func:`run_robot` waits on a
:class:`~rl_hardware.gpio.Clock`, the wall clock by default, with the motor signals turned into an
exit (:func:`~rl_hardware.linux_gpio.exit_on_signals`), so the main thread unwinds and halts the drive.

Standard library and :mod:`rl_hardware` only.
"""

import sys
import warnings
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

from rl_hardware.audio.speaker import Clip
from rl_hardware.gpio import Clock
from rl_hardware.led import Pattern
from rl_hardware.linux_gpio import MOTOR_SIGNALS, MonotonicClock, exit_on_signals
from rl_hardware.runtime.contract import Inbox, Outputs, RobotStep, Sensors, Silence
from rl_hardware.runtime.hardware import HardwareBundle, Stoppable, Ticked
from rl_hardware.runtime.lights import PatternPlayer
from rl_hardware.runtime.sound import SoundPlayer
from rl_hardware.values import check_positive_int

#: The default tick period: 100 ms, the period SLAM and the follower are tuned for.
DEFAULT_PERIOD_NS = 100_000_000
# Frames from a warning given in a tick or a stop back to run_*'s caller: _warn_once, the _Loop
# method, _run, run_*, the caller. A drop from _apply's helper is one frame deeper.
_LOOP_WARNING = 6


@dataclass(frozen=True)
class RunParams:
    """A run's settings.

    Args:
        period_ns: Time between two ticks (a positive whole number of nanoseconds).

    Raises:
        ValueError: A period that is not a positive whole number.
    """

    period_ns: int = DEFAULT_PERIOD_NS

    def __post_init__(self) -> None:
        check_positive_int("RunParams", "period_ns", self.period_ns)


def check_watchdog(watchdog_ns: int, params: RunParams | None = None) -> None:
    """Refuse a drive watchdog shorter than two of the runner's periods.

    The runner commands the drive once a tick, after the tick's sensors are read; a range finder's
    reading can take half a period, so two commands may be up to about one and a half periods apart.
    A watchdog shorter than two periods would stop the robot between them.

    Args:
        watchdog_ns: The drive's watchdog
            (:attr:`DriveParams.watchdog_ns <rl_hardware.drive.DriveParams.watchdog_ns>`).
        params: The run's settings; None for :class:`RunParams` defaults.

    Raises:
        ValueError: The watchdog is too short, with the shortest one accepted.
    """
    params = RunParams() if params is None else params
    floor = 2 * params.period_ns
    if watchdog_ns < floor:
        raise ValueError(
            f"a step run every {params.period_ns / 1e6:g} ms needs a drive watchdog of at least "
            f"{floor / 1e6:g} ms, got {watchdog_ns / 1e6:g} ms: a tick delayed by a sensor's "
            "reading would let it stop the robot between two commands."
        )


@dataclass(frozen=True)
class Overrun:
    """A tick that ended after the next deadline.

    Attributes:
        tick_ns: The deadline the tick was due at.
        took_ns: How long it ran, from its start.
        missed: How many deadlines passed during it (skipped).
    """

    tick_ns: int
    took_ns: int
    missed: int


@dataclass
class RunReport:
    """How a run went.

    Attributes:
        ticks: Ticks run.
        overruns: Ticks that overran.
        worst_tick_ns: The longest tick.
        quantised_patterns: Patterns started whose shortest step is under the period: they play,
            but only the steps a tick falls in are seen.
        dropped: Outputs for a light (``light:<name>``), an actuator (``actuator:<name>``) or a
            speaker (``speaker``) the bundle lacks, counted by name.
        sound_failures: How many times the speaker failed.
    """

    ticks: int = 0
    overruns: int = 0
    worst_tick_ns: int = 0
    quantised_patterns: int = 0
    dropped: Counter[str] = field(default_factory=Counter)
    sound_failures: int = 0


class VirtualWorld(Protocol):
    """What :func:`run_virtual` waits on: :class:`~rl_hardware.virtual.VirtualRobot` is one."""

    @property
    def clock(self) -> Clock:
        """The world's clock."""
        ...

    def advance(self, duration_ns: int) -> None:
        """Advance the world by ``duration_ns`` of its clock."""
        ...


def next_deadline(due_ns: int, period_ns: int, now_ns: int) -> tuple[int, int]:
    """The next tick's deadline on the grid of ``due_ns`` (the tick just run) and ``period_ns``,
    given that tick ended at ``now_ns``, and how many deadlines it missed.

    The deadline is the first one at or after ``now_ns`` past ``due_ns``: ``due_ns + period_ns``
    when the tick ended in time (a tick that ends on it is in time), later by whole periods, each a
    deadline missed, when it did not.
    """
    periods = max(1, -((due_ns - now_ns) // period_ns))  # whole periods to now, rounded up
    return due_ns + periods * period_ns, periods - 1


class _Loop:
    """One run's state: the players, whose turn it is among the range finders, the warnings given
    and the report."""

    def __init__(
        self, step: RobotStep, bundle: HardwareBundle, period_ns: int, clock: Clock
    ) -> None:
        self._step = step
        self._clock = clock
        self._sound = (
            None if bundle.speaker is None else SoundPlayer(bundle.speaker, bundle.sound_log)
        )
        self._bundle = bundle
        self._period_ns = period_ns
        self._players = {name: PatternPlayer(light) for name, light in bundle.lights.items()}
        # Taken once, as the lights are: what is commanded in this run is what is stopped.
        self._actuators = dict(bundle.actuators)
        self._stops = [
            actuator.stop
            for actuator in self._actuators.values()
            if isinstance(actuator, Stoppable)
        ]
        self._finders = list(bundle.range_finders.items())
        self._turn = 0
        self._warned: set[str] = set()
        self.report = RunReport()

    def tick(self, now_ns: int, inbox: Inbox | None) -> None:
        """Read the sensors, step, and apply the outputs (see the module docstring)."""
        self._apply(self._step.step(now_ns, self._read(inbox)), now_ns)
        for player in self._players.values():
            player.tick(now_ns)
        for actuator in self._actuators.values():
            if isinstance(actuator, Ticked):
                actuator.tick(now_ns)
        if self._sound is not None:
            self._sound.tick(now_ns)
            self._note_sound_failures()
        self.report.ticks += 1

    def stop(self) -> list[BaseException]:
        """Halt the drive, stop every actuator that can stop, cut the sound, then darken every light
        (ending its pattern), each whatever the others did, a Ctrl-C included; returns what failed,
        in that order."""
        actions: list[Callable[[], object]] = [self._bundle.drive.halt]
        actions += self._stops
        sound = self._sound
        if sound is not None:
            actions.append(lambda: sound.stop(self._clock.now_ns()))
        actions += [player.darken for player in self._players.values()]
        if sound is not None:
            actions.append(self._note_sound_failures)
        failures = []
        for action in actions:
            try:
                action()
            except BaseException as failure:  # the next must still run, even on Ctrl-C
                failures.append(failure)
        return failures

    def _read(self, inbox: Inbox | None) -> Sensors:
        bundle = self._bundle
        wheel_travel = None if bundle.encoders is None else bundle.encoders.read()
        scan = None if bundle.lidar is None else bundle.lidar.read()
        ranges = {}
        if self._finders:
            name, finder = self._finders[self._turn % len(self._finders)]
            self._turn += 1
            ranges[name] = finder.measure()
        detections = {}
        for name, detector in bundle.detectors.items():
            frame = detector.read()
            if frame is not None:
                detections[name] = frame
        drive_halted = bundle.drive.halted
        # Last, after the latch: a halt seen above was made after its stop was posted (the contract's
        # rule for a direct halt), so its stop is in this drain.
        events = () if inbox is None else inbox.drain()
        return Sensors(
            scan=scan,
            wheel_travel=wheel_travel,
            ranges=ranges,
            drive_halted=drive_halted,
            events=events,
            detections=detections,
        )

    def _apply(self, outputs: Outputs, now_ns: int) -> None:
        drive = self._bundle.drive
        if outputs.halt:
            drive.halt()
        elif outputs.resume:
            drive.resume()
        if outputs.command is not None:
            drive.command(*outputs.command)
        for name, request in outputs.lights.items():
            player = self._players.get(name)
            if player is None:
                self._drop("light", name)
            elif isinstance(request, Pattern):
                self._check_resolution(request)
                player.start(request, now_ns)
            else:
                player.set(request)
        for name, value in outputs.actuators.items():
            actuator = self._actuators.get(name)
            if actuator is None:
                self._drop("actuator", name)
            else:
                actuator.command(value)
        if outputs.sound is not None:
            self._apply_sound(outputs.sound, now_ns)

    def _apply_sound(self, sound: Clip | Silence, now_ns: int) -> None:
        if self._sound is None:
            self.report.dropped["speaker"] += 1
            self._warn_once(
                "speaker", "The robot has no speaker: its sounds are dropped.", _LOOP_WARNING + 1
            )
        elif isinstance(sound, Silence):
            self._sound.stop(now_ns)
        else:
            self._sound.start(sound, now_ns)

    def _note_sound_failures(self) -> None:
        """Copy the speaker's failures into the report, warning of the first."""
        if self._sound is None or not self._sound.failures:
            return
        self.report.sound_failures = self._sound.failures
        self._warn_once(
            "sound",
            f"The speaker failed, and the run goes on: {self._sound.last_error}",
            _LOOP_WARNING,
        )

    def _drop(self, kind: str, name: str) -> None:
        key = f"{kind}:{name}"
        self.report.dropped[key] += 1
        self._warn_once(key, f"The robot has no {kind} {name!r}: its outputs are dropped.")

    def _check_resolution(self, pattern: Pattern) -> None:
        if min(duration for _, duration in pattern.steps) < self._period_ns:
            self.report.quantised_patterns += 1
            self._warn_once(
                "pattern",
                f"A light pattern has a step shorter than the runner's period "
                f"({self._period_ns / 1e6:g} ms): it is seen only when a tick falls in it.",
            )

    def _warn_once(self, key: str, message: str, stacklevel: int = 7) -> None:
        """Warn once for ``key``, at run_*'s caller: ``stacklevel`` frames up (7 from a helper of
        :meth:`_apply`)."""
        if key not in self._warned:
            self._warned.add(key)
            warnings.warn(message, RuntimeWarning, stacklevel=stacklevel)


def _run(
    step: RobotStep,
    bundle: HardwareBundle,
    clock: Clock,
    wait: Callable[[int], None],
    params: RunParams | None,
    inbox: Inbox | None,
    until: Callable[[], bool] | None,
    max_ns: int | None,
    on_overrun: Callable[[Overrun], None] | None,
) -> RunReport:
    """The loop both runners share; ``wait`` waits a duration on ``clock``."""
    params = RunParams() if params is None else params
    loop = _Loop(step, bundle, params.period_ns, clock)
    report = loop.report
    try:
        due = clock.now_ns()
        end = None if max_ns is None else due + max_ns

        def over() -> bool:
            return (end is not None and due >= end) or (until is not None and until())

        while not over():
            start = clock.now_ns()
            loop.tick(start, inbox)
            finished = clock.now_ns()
            report.worst_tick_ns = max(report.worst_tick_ns, finished - start)
            following, missed = next_deadline(due, params.period_ns, finished)
            if missed:
                report.overruns += 1
                if on_overrun is not None:
                    on_overrun(Overrun(due, finished - start, missed))
            due = following
            if over():  # before the wait: the last command must not stand a period more
                break
            remaining = due - clock.now_ns()
            if remaining > 0:
                wait(remaining)
    except BaseException as error:
        outcome = _outcome(error, loop.stop())
        if outcome is error:
            raise
        raise outcome from error
    failures = loop.stop()
    if failures:
        raise _outcome(None, failures)
    return report


def _outcome(error: BaseException | None, failures: list[BaseException]) -> BaseException:
    """The one exception to raise after the robot was stopped, the others noted on it: an interrupt
    or exit first, then the run's own ``error``, then the first of the ``failures`` to stop. There
    is at least one."""
    candidates = ([] if error is None else [error]) + failures
    chosen = next((c for c in candidates if not isinstance(c, Exception)), candidates[0])
    for other in candidates:
        if other is not chosen:
            told = "The run had failed first with" if other is error else "Stopping it failed too:"
            chosen.add_note(f"{told} {other!r}")
    return chosen


def run_virtual(
    step: RobotStep,
    bundle: HardwareBundle,
    world: VirtualWorld,
    params: RunParams | None = None,
    *,
    inbox: Inbox | None = None,
    until: Callable[[], bool] | None = None,
    max_ns: int | None = None,
    on_overrun: Callable[[Overrun], None] | None = None,
) -> RunReport:
    """Run ``step`` on ``bundle`` in ``world``'s virtual time, on this thread (see the module
    docstring).

    Args:
        step: The robot's step.
        bundle: The robot's hardware.
        world: What advances between ticks: the virtual robot, or a virtual clock.
        params: The period; None for :class:`RunParams` defaults.
        inbox: Where other threads post events for the step.
        until: Checked before each tick and after it; the run ends when it returns True.
        max_ns: No tick is due this long or longer after the start, on ``world``'s clock; None
            for no limit.
        on_overrun: Told of each overrun; None counts them only.

    Returns:
        How the run went.

    Raises:
        Exception: What the step, a sensor or an actuator raised, the robot stopped first; or,
            after a clean end, what stopping it raised.
    """
    return _run(step, bundle, world.clock, world.advance, params, inbox, until, max_ns, on_overrun)


def _print_overrun(overrun: Overrun) -> None:
    print(
        f"tick at {overrun.tick_ns / 1e9:.3f} s overran: {overrun.took_ns / 1e6:.1f} ms, "
        f"{overrun.missed} tick(s) skipped",
        file=sys.stderr,
    )


def run_robot(
    step: RobotStep,
    bundle: HardwareBundle,
    params: RunParams | None = None,
    *,
    clock: Clock | None = None,
    signals: tuple[int, ...] = MOTOR_SIGNALS,
    inbox: Inbox | None = None,
    until: Callable[[], bool] | None = None,
    max_ns: int | None = None,
    on_overrun: Callable[[Overrun], None] | None = _print_overrun,
) -> RunReport:
    """Run ``step`` on ``bundle`` on the wall clock, from the main thread (see the module docstring).

    Each of ``signals`` ends the run as an exception (Ctrl-C as ``KeyboardInterrupt``, the others
    as ``SystemExit``), with the drive halted: with :data:`~rl_hardware.linux_gpio.MOTOR_SIGNALS`,
    Ctrl-Z and Ctrl-\\ end it too rather than suspend or kill it with its motors running.

    Args:
        step: The robot's step.
        bundle: The robot's hardware; its drive ticks itself (:meth:`DifferentialDrive.start
            <rl_hardware.drive.DifferentialDrive.start>`).
        params: The period; None for :class:`RunParams` defaults.
        clock: What the ticks are timed and waited on; None for
            :class:`~rl_hardware.linux_gpio.MonotonicClock`.
        signals: The signals that end the run.
        inbox: Where other threads post events for the step.
        until: Checked before each tick and after it; the run ends when it returns True.
        max_ns: No tick is due this long or longer after the start, on ``clock``; None for no
            limit.
        on_overrun: Told of each overrun; by default it is printed to stderr.

    Returns:
        How the run went.

    Raises:
        GpioError: Not called from the main thread, where Python delivers signals.
        KeyboardInterrupt: Ctrl-C, even while the robot is being stopped; the robot is stopped first.
        SystemExit: Another of ``signals``; the robot is stopped first.
        Exception: What the step, a sensor or an actuator raised, the robot stopped first; or,
            after a clean end, what stopping it raised.
    """
    clock = MonotonicClock() if clock is None else clock
    with exit_on_signals(signals):
        return _run(step, bundle, clock, clock.sleep_ns, params, inbox, until, max_ns, on_overrun)
