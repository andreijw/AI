"""Voice as a source for the command arbiter: the listener's events folded into a request each tick.

:class:`VoiceSource` is a :class:`~rl_hardware.runtime.contract.RobotStep`, at user priority in an
:class:`~rl_hardware.runtime.arbiter.ArbiterStep`. The listener (:mod:`~rl_hardware.voice.listener`)
decides what was said and halts the drive on a stop word and on its own failures; this step leases,
resumes and lights, through the arbiter, which alone reaches the drive. Each tick it folds the tick's
events, in order, into one request:

1. **A stop in the tick wins, whatever the order.** Each
   :class:`~rl_hardware.voice.events.VoiceHalt`, a stop word heard, asks for a halt and ends the
   lease, **even when the drive is already halted**: the arbiter then holds the stop as voice's,
   which only voice's "robot resume" or a source of higher priority lifts. A resume or a move heard in
   the same tick is ignored (``a stop heard in the same tick``). With ``start_halted`` the first tick
   asks for a halt as well, and a resume or a move on it is ignored as ``not started``. A halt is
   recorded once for a run of them while the drive stays halted, and a stop once more after a
   failure's halt: it is a hold the keys cannot lift.
2. **The listener's failures are not stops** (the maintainer's decisions, 2026-12-23). A
   :class:`~rl_hardware.voice.events.VoiceFault` asks for nothing: it ends the lease, records the
   halt when the listener made one (the first of a run of failures), and makes a resume or a move in
   its tick ignored (``the listener failing in the same tick``). The halt it made is no source's
   request, so the arbiter holds it as the drive's: the keys' Home lifts it, and so does voice's own
   "robot resume" once the listener has recovered (until then the listener posts a resume or a move
   with no intent, recorded as ``heard while the listener is failing``).
3. **A resume** asks for one, and the drive counts as running for the rest of the tick (the arbiter
   takes resumes before drives); with the drive running it is ignored (``not halted``).
4. **A move** starts a lease from the tick's time: ``move_lease_ns`` for forward and back,
   ``turn_lease_ns`` for a turn. While halted it is ignored (``halted: say "robot resume" first``).
5. **The lights** switch the source's ``light``, halted or not; with none, ``no lights``.
6. **A task** (:class:`~rl_hardware.voice.intents.GoTo`, :class:`~rl_hardware.voice.intents.Explore`)
   is the task list's: the executive takes it from the same event (its ``event_tasks``), so this step
   asks nothing of the arbiter and records it as ``handed to the task list``, also in a stop's tick
   (the task waits under the stop, as a stop pauses any task, until "robot resume").
7. **A transcript with no command**, or a command with no handler here, is recorded as ignored.

After the fold: a drive halted at the tick's start, with no resume asked, ends the lease, whoever
halted it. **A lease asks for its command every tick** until it ends, then falls silent and records
``lease over``: the arbiter sends ``(0, 0)`` or hands the drive on. **A listener that falls silent
ends the lease:** while one runs, if the newest of the listener's times (a frame's end, a heard
transcript, a stop, a failure) is more than ``stale_ns`` old, it falls silent and records
``voice not listening: recognition N ms behind``, once. It asks for no halt: that would hold as
voice's, which the keys cannot lift, and would halt the keys when they hold the drive, voice's lease
forfeited to them. With no lease, nothing is asked. A
:class:`~rl_hardware.voice.events.ListenFailed` (a failure, which halted the drive unless the
listener was failing already, and its thread has ended) ends the lease and is recorded
(``voice not listening: <error>``); the run goes on for the other sources.

**The trade-offs**, accepted with the maintainer's decisions of 2026-12-23:

- While the keys drive over a failing listener, a spoken stop reaches the drive late by the lag, or
  not at all if its audio was lost.
- A listener failure that starts while the keys hold the drive halts them once; their Home lifts it.
- A stale lease is not a halt: the arbiter sends ``(0, 0)``, which ramps the drive down (about
  v²/(2·max_accel) further than a halt), or hands the drive to a lower source that asks for it. A
  hung recogniser thus starts to stop the robot after ``stale_ns`` plus at most one tick; on the
  robot the listener's watch also halts the drive once, whoever drives, when no frame is done
  within ``max_lag_ns``.
- The listener halts for a failure once per run of failures, and the run ends only after 1 s heard
  in time, so a listener hovering at ``max_lag_ns`` does not halt the keys again and again.
- A halt that lands between a tick's drain and a resume decided on that tick is lifted by that
  resume. For a spoken stop the next tick drains it and halts again; a failure's halt is not made
  again, as its fault asks for nothing: the drive runs on for whoever drives it (not voice, whose
  lease the fault ends).

Events that are not voice's (a key code) are ignored. :attr:`VoiceSource.events` records what was
done or declined, at the listener's time for what was heard and the tick's for a lease's end, a
silent listener, a failed one and the start.

Imports :mod:`rl_hardware.runtime.contract` (NumPy), so it is not one of the portable modules.
"""

from typing import NamedTuple

from rl_hardware.led import Pattern
from rl_hardware.runtime.contract import Outputs, Sensors
from rl_hardware.values import check_positive_int
from rl_hardware.voice.events import (
    Action,
    Heard,
    Listened,
    ListenFailed,
    VoiceEvent,
    VoiceFault,
    VoiceHalt,
)
from rl_hardware.voice.intents import Direction, Explore, GoTo, Intent, Lights, Move, Resume
from rl_hardware.voice.settings import VoiceSettings
from rl_hardware.voice.speech import Transcript

#: How a task heard is recorded: the executive takes it from the same event.
TASK_HANDED = "handed to the task list"
#: Why a resume or a move heard with a stop is not acted on.
SAME_TICK = "a stop heard in the same tick"
#: Why a resume or a move heard with one of the listener's failures is not acted on.
FAILING = "the listener failing in the same tick"
#: How a lease ends when its listener fell silent, and how a failed listener is recorded.
NOT_LISTENING = "voice not listening"
#: The halt of a source that starts halted, and why a resume or a move on its first tick is ignored.
NOT_STARTED = "not started"
_STOP, _FAULT = "stop", "fault"  # a halt of voice's own (spoken, or the start); a failure's


class _Lease(NamedTuple):
    v: float
    omega: float
    until_ns: int


class _Tick:
    """One tick's request as the fold builds it."""

    def __init__(self, halted: bool, stopping: str | None, halt: bool) -> None:
        self.halted = halted  # the drive, as far as this tick knows
        self.stopping = stopping  # why no resume or move counts this tick, whatever the order
        self.halt = halt  # a stop of voice's own: a spoken stop, or the start
        self.resume = False
        self.lights: dict[str, Pattern | bool] = {}


class VoiceSource:
    """The listener's events as requests to the arbiter (see the module docstring).

    Args:
        settings: Speeds, leases, the wake word (named in a refusal) and ``max_lag_ns``.
        light: The light, by its name in the run's bundle, that "lights on" and "lights off" switch;
            None for none.
        start_halted: Ask for a halt on the first tick (``not started``), so that only voice's
            "robot resume" starts the robot.
        stale_ns: How old the listener's newest time may be while a lease runs; None for the
            settings' ``max_lag_ns``.

    Raises:
        ValueError: ``stale_ns`` is not a positive whole number.
    """

    def __init__(
        self,
        settings: VoiceSettings | None = None,
        *,
        light: str | None = None,
        start_halted: bool = False,
        stale_ns: int | None = None,
    ) -> None:
        self._settings = VoiceSettings() if settings is None else settings
        self._light = light
        self._stale_ns = self._settings.max_lag_ns if stale_ns is None else stale_ns
        check_positive_int("VoiceSource", "stale_ns", self._stale_ns)
        #: Everything done or declined, in order.
        self.events: list[VoiceEvent] = []
        self._lease: _Lease | None = None
        self._heard_ns: int | None = None  # the listener's newest time
        self._halt_shown: str | None = None  # the halt recorded in this run: _STOP or _FAULT
        self._starting = start_halted

    def step(self, now_ns: int, sensors: Sensors) -> Outputs:
        """This tick's request from its events (see the module docstring)."""
        if not sensors.drive_halted:
            self._halt_shown = None  # the drive ran: a later halt is a new run
        spoken = any(isinstance(event, VoiceHalt) for event in sensors.events)
        stopping = None
        if spoken:
            stopping = SAME_TICK
        elif any(isinstance(event, VoiceFault) for event in sensors.events):
            stopping = FAILING
        elif self._starting:
            stopping = NOT_STARTED
        tick = _Tick(sensors.drive_halted, stopping, spoken or self._starting)
        if self._starting:
            self._starting = False
            self._halted(now_ns, _STOP, NOT_STARTED)
        for event in sensors.events:
            match event:
                case VoiceHalt():
                    self._heard(event.time_ns)
                    self._halted(event.time_ns, _STOP, event.reason, event.transcript)
                case VoiceFault():  # not asked as a halt: the latch is the drive's, keys lift it
                    self._heard(event.time_ns)
                    self._lease = None
                    if event.halted:
                        self._halted(event.time_ns, _FAULT, event.reason)
                case Heard():
                    self._heard(event.time_ns)
                    self._fold(now_ns, tick, event)
                case Listened():
                    self._heard(event.end_ns)
                case ListenFailed():  # it halted as a failure, and its thread has ended
                    self._lease = None
                    self._record(now_ns, Action.IGNORE, f"{NOT_LISTENING}: {event.error!r}")
        if sensors.drive_halted and not tick.resume:
            self._lease = None  # a halt from any source ends the lease
        command = None if tick.halt else self._leased(now_ns)
        return Outputs(command=command, halt=tick.halt, resume=tick.resume, lights=tick.lights)

    def _record(
        self,
        time_ns: int,
        action: Action,
        reason: str,
        transcript: Transcript | None = None,
        intent: Intent | None = None,
    ) -> None:
        self.events.append(VoiceEvent(time_ns, action, reason, transcript, intent))

    def _heard(self, time_ns: int) -> None:
        if self._heard_ns is None or time_ns > self._heard_ns:
            self._heard_ns = time_ns

    def _halted(
        self, time_ns: int, kind: str, reason: str, transcript: Transcript | None = None
    ) -> None:
        """A halt of ``kind``: its lease ends, and its line is recorded once for a run of halts,
        and once more for a stop of voice's own after a failure's: a hold the keys cannot lift."""
        self._lease = None
        if self._halt_shown is None or (kind == _STOP and self._halt_shown == _FAULT):
            self._halt_shown = kind
            self._record(time_ns, Action.HALT, reason, transcript)

    def _fold(self, now_ns: int, tick: _Tick, heard: Heard) -> None:
        """Fold one heard transcript into the tick's request."""
        time_ns, transcript, intent = heard.time_ns, heard.transcript, heard.intent
        match intent:
            case None:
                self._record(time_ns, Action.IGNORE, heard.reason, transcript)
            case Lights(on=on):
                if self._light is None:
                    self._record(time_ns, Action.IGNORE, "no lights", transcript, intent)
                else:
                    tick.lights[self._light] = on
                    self._record(time_ns, Action.LIGHTS, "on" if on else "off", transcript, intent)
            case GoTo() | Explore():
                self._record(time_ns, Action.TASK, TASK_HANDED, transcript, intent)
            case Resume() | Move() if tick.stopping is not None:
                self._record(time_ns, Action.IGNORE, tick.stopping, transcript, intent)
            case Resume():
                if not tick.halted:
                    self._record(time_ns, Action.IGNORE, "not halted", transcript, intent)
                else:
                    tick.resume, tick.halted = True, False  # the arbiter takes resumes first
                    self._record(time_ns, Action.RESUME, "asked", transcript, intent)
            case Move() if tick.halted:
                resume = " ".join(filter(None, (self._settings.wake_word, "resume")))
                reason = f'halted: say "{resume}" first'
                self._record(time_ns, Action.IGNORE, reason, transcript, intent)
            case Move(direction=direction):
                s = self._settings
                v, omega, lease_ns = {
                    Direction.FORWARD: (s.forward_speed, 0.0, s.move_lease_ns),
                    Direction.BACK: (-s.forward_speed, 0.0, s.move_lease_ns),
                    Direction.LEFT: (0.0, s.turn_rate, s.turn_lease_ns),
                    Direction.RIGHT: (0.0, -s.turn_rate, s.turn_lease_ns),
                }[direction]
                self._lease = _Lease(v, omega, now_ns + lease_ns)
                reason = f"{direction.value} for {lease_ns / 1e9:g} s"
                self._record(time_ns, Action.MOVE, reason, transcript, intent)
            case _:
                reason = f"no handler for {intent!r}"
                self._record(time_ns, Action.IGNORE, reason, transcript, intent)

    def _leased(self, now_ns: int) -> tuple[float, float] | None:
        """The lease's command this tick, or None: ended, or its listener fell silent."""
        lease = self._lease
        if lease is None:
            return None
        behind_ns = now_ns - (now_ns if self._heard_ns is None else self._heard_ns)
        if behind_ns > self._stale_ns:  # no halt: it would hold as voice's, keys holding or not
            self._lease = None
            reason = f"{NOT_LISTENING}: recognition {behind_ns / 1e6:.0f} ms behind"
            self._record(now_ns, Action.LEASE_END, reason)
            return None
        if now_ns < lease.until_ns:
            return (lease.v, lease.omega)
        self._lease = None
        self._record(now_ns, Action.LEASE_END, "lease over")
        return None
