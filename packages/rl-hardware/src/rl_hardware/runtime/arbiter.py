"""The command arbiter: several command sources, one drive.

An :class:`ArbiterStep` is a robot step (:class:`~rl_hardware.runtime.contract.RobotStep`) over named
*sources*, each a robot step of its own with a :class:`Priority`: the keys, an exploring step, later
voice and a task executive. Each tick every source is stepped, in the order given, with the tick's
:class:`~rl_hardware.runtime.contract.Sensors`, and its :class:`~rl_hardware.runtime.contract.Outputs`
is its request: a ``command`` asks for the drive this tick, ``halt`` is a stop and ``resume`` asks for
a resume. The :class:`Arbiter` decides, and only its halt, resume and command reach the drive; the
sources' lights, actuators and sounds pass through, merged (on one name, the later source wins; of
the sounds asked in a tick, the last source's).

**The rules**, each tick, in this order:

1. **A stop wins.** A stop from any source halts the drive on this tick and ends the holder's drive;
   every resume and drive asked for in the same tick is refused, whatever the order. The stop holds
   under its source's name, even when the drive was already halted; a source whose stop still holds
   adds nothing by stopping again while the drive is halted, and is not recorded again (a listener
   that lags stops every frame).
2. **A halt the arbiter did not order** (a direct :meth:`~rl_hardware.drive.DifferentialDrive.halt`, an
   e-stop, a run that starts halted) holds as :data:`DRIVE`'s, ranked as autonomy, and ends the
   holder's drive, as a stop does. The exception: a latch that rose since the last tick, with no stop
   holding and a stop on this tick, is that stop's. A source that halts the drive directly (voice)
   posts its stop first, and the runners read the latch before they drain the inbox, so its halt
   comes with its stop. An outside halt is seen only while no stop holds: the drive's latch cannot
   show a second halt, so one made under a source's stop is lifted with that stop (an e-stop is to
   get a hold of its own).
3. **Who lifts a stop.** A resume lifts the stops held by its own source and by every source of lower
   priority: the keys lift the explorer's stop and :data:`DRIVE`'s, not voice's. The drive resumes once
   no stop holds; a resume that leaves one is refused, naming who holds it, and lifts no other
   source's stop, only withdrawing its own, which its refusal says (so two stops of one rank are
   lifted one by one). Once the
   drive resumes, later resumes on the same tick are ignored.
4. **A stop that still holds is kept.** Holds left while the drive runs (resumed behind the arbiter's
   back) halt it again.
5. **The drive** goes to the highest priority asking for it. A source holds it while it keeps asking,
   so silence hands it back, and the next asking takes it on the same tick. At equal priority the
   holder keeps it until another starts asking or changes its command: two steady sources do not
   trade it every tick. A non-holder that starts asking or changes its command takes it; of several,
   the later in the order. **A holder that loses the drive so, to one of its own rank, forfeits it**:
   asking the same again does not take it back, even once that source has let go, until it starts
   asking anew or changes its command (a voice lease the keys took over does not drive again when the
   keys let go). A holder that changed its own command on the tick it lost does not forfeit: its new
   command counts as its edge, and takes the drive once the other lets go. Losing the drive to a
   higher rank or to a stop is no forfeit. Resumes come before drives, so a resume and a command on
   one tick drive.
6. **What is sent.** Nothing while halted; otherwise the holder's command, or ``(0, 0)`` when nobody
   holds the drive, which ramps it down and keeps its watchdog fed.

Every change is a :class:`Decision`, handed over once by :meth:`Arbiter.decisions`: who took the drive
and who lost it, each stop and resume, and every refusal with its reason, once for a run of the same
refusal on consecutive ticks (an explorer refused for 100 ticks is one decision). :func:`decision_line`
writes one as a line of text.

The arbiter counts ticks, not time, and is touched only on the loop's thread; another thread reaches a
source through the run's :class:`~rl_hardware.runtime.contract.Inbox`. A robot's own step need not use
it: it is how the framework's loops put several sources on one drive.

Standard library and :mod:`rl_hardware.runtime.contract` only.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from enum import Enum, IntEnum
from typing import Literal

from rl_hardware.audio.speaker import Clip
from rl_hardware.led import Pattern
from rl_hardware.runtime.contract import Outputs, RobotStep, Sensors, Silence

#: The name a halt the arbiter did not order holds under; no source may take it.
DRIVE = "drive"

_IDLE = (0.0, 0.0)

type Kind = Literal["drive", "stop", "resume"]


class Priority(IntEnum):
    """A source's rank for the drive; a stop outranks them all."""

    AUTONOMY = 0
    USER = 1
    REFLEX = 2


class Outcome(Enum):
    """What became of a request."""

    ACCEPTED = "accepted"
    REFUSED = "refused"
    ENDED = "ended"
    IGNORED = "ignored"


@dataclass(frozen=True)
class Decision:
    """One thing the arbiter decided.

    Attributes:
        time_ns: The tick's time.
        source: The source it concerns, or :data:`DRIVE`.
        kind: ``"drive"``, ``"stop"`` or ``"resume"``.
        outcome: What became of it.
        reason: Why, in words.
    """

    time_ns: int
    source: str
    kind: Kind
    outcome: Outcome
    reason: str


def decision_line(decision: Decision) -> str:
    """``decision`` as one line, time first: ``   1.50 s  keys drive accepted: took the drive``."""
    return (
        f"{decision.time_ns / 1e9:7.2f} s  {decision.source} {decision.kind} "
        f"{decision.outcome.value}: {decision.reason}"
    )


def _priorities(sources: Mapping[str, Priority]) -> dict[str, Priority]:
    if not sources:
        raise ValueError("The arbiter needs at least one source.")
    for name, priority in sources.items():
        if not isinstance(name, str) or not name:
            raise ValueError(f"A source's name must be a non-empty string, got {name!r}.")
        if name == DRIVE:
            raise ValueError(f"{DRIVE!r} is reserved for halts the arbiter did not order.")
        if not isinstance(priority, Priority):
            raise ValueError(f"Source {name!r} needs a Priority, got {priority!r}.")
    return dict(sources)


def _held_by(holds: Mapping[str, Priority]) -> str:
    return "held by " + ", ".join(
        f"{name} ({priority.name.lower()})" for name, priority in holds.items()
    )


class Arbiter:
    """The rules of the module docstring, ticked by :class:`ArbiterStep` (or by hand).

    Args:
        sources: Each source's priority, in the order its requests are taken.

    Raises:
        ValueError: No source, a name that is empty or :data:`DRIVE`, or a priority that is not a
            :class:`Priority`.
    """

    def __init__(self, sources: Mapping[str, Priority]) -> None:
        self._priority = _priorities(sources)
        self._order = {name: index for index, name in enumerate(self._priority)}
        self._holder: str | None = None
        self._holds: dict[str, Priority] = {}
        self._last: dict[str, tuple[float, float]] = {}  # each source's command last tick
        self._latch_was: bool | None = None  # the drive's latch last tick; None before the first
        self._forfeited: dict[str, str] = {}  # who lost the drive to a peer's edge, to whom
        self._refused: set[tuple[str, Kind, str]] = set()  # last tick's refusals
        self._refusing: set[tuple[str, Kind, str]] = set()  # this tick's
        self._decisions: list[Decision] = []
        self._now = 0

    def decisions(self) -> tuple[Decision, ...]:
        """Every decision since the last call, oldest first."""
        decisions, self._decisions = tuple(self._decisions), []
        return decisions

    def tick(
        self, now_ns: int, requests: Sequence[tuple[str, Outputs]], drive_halted: bool
    ) -> Outputs:
        """This tick's halt, resume and command from the sources' ``requests``, ``(name, outputs)``
        in the sources' order, and the drive's latch; lights, actuators and sound are not looked at.

        Raises:
            ValueError: A request from a name that is not a source.
        """
        for name, _ in requests:
            if name not in self._priority:
                raise ValueError(f"{name!r} is not a source of this arbiter.")
        self._now = now_ns
        self._refusing = set()
        stops = [name for name, asked in requests if asked.halt]
        resumes = [name for name, asked in requests if asked.resume]
        commands = {name: asked.command for name, asked in requests if asked.command is not None}
        halt = resume = False
        halted = drive_halted
        refusal = "halted"
        claimed = self._attribute_latch(drive_halted, bool(stops))
        self._expire_forfeits(commands)
        if stops:
            self._stop(stops, halted and not claimed)
            halt = halted = True
            refusal = "a stop in the same tick wins"
            for name in resumes:
                self._refuse(name, "resume", refusal)
        else:
            resumed_by = None
            for name in resumes:
                if resumed_by is not None:
                    reason = f"already resumed by {resumed_by} on this tick"
                    self._record(name, "resume", Outcome.IGNORED, reason)
                elif self._resume(name, halted):
                    resume, halted, resumed_by = True, False, name
            if self._holds and not halted:
                held = _held_by(self._holds)
                self._record(DRIVE, "stop", Outcome.ACCEPTED, f"resumed while {held}: halted again")
                halt = halted = True
        command = self._drive(commands, halted, refusal)
        # Halted or not: an edge is a change from the last tick, so a source that asked the same
        # through a stop has none after the resume, and of several such the later in the order wins.
        self._last = commands
        self._refused = self._refusing
        return Outputs(command=command, halt=halt, resume=resume)

    def _attribute_latch(self, drive_halted: bool, stopping: bool) -> bool:
        """Hold a halt nobody ordered as :data:`DRIVE`'s; returns whether this tick's stop claims it.

        A latch that rose since the last tick, with no stop holding and a stop on this tick, is that
        stop's: a direct halt posts its stop first (the contract), and the runners read the latch
        before the inbox. Any other halt nobody ordered holds as the drive's, a run that starts
        halted included.
        """
        claimed = stopping and self._latch_was is False and not self._holds
        if drive_halted and not self._holds and not claimed:
            self._hold_for_the_drive()
        self._latch_was = drive_halted
        return claimed

    def _expire_forfeits(self, commands: Mapping[str, tuple[float, float]]) -> None:
        """An edge, or silence, ends a forfeit: a command other than last tick's, or none."""
        for name in [
            name for name in self._forfeited if self._last.get(name) != commands.get(name)
        ]:
            del self._forfeited[name]

    def _record(self, source: str, kind: Kind, outcome: Outcome, reason: str) -> None:
        self._decisions.append(Decision(self._now, source, kind, outcome, reason))

    def _refuse(self, source: str, kind: Kind, reason: str) -> None:
        key = (source, kind, reason)
        self._refusing.add(key)
        if key not in self._refused:  # once for a run of the same refusal
            self._record(source, kind, Outcome.REFUSED, reason)

    def _end_holder(self, reason: str) -> None:
        if self._holder is not None:
            self._record(self._holder, "drive", Outcome.ENDED, reason)
            self._holder = None

    def _stop(self, stops: list[str], halted: bool) -> None:
        for name in stops:
            if halted and name in self._holds:
                continue  # its stop still holds: nothing new (a lagging listener stops every frame)
            self._holds[name] = self._priority[name]
            self._record(name, "stop", Outcome.ACCEPTED, "already halted" if halted else "halted")
        self._end_holder(f"stopped by {stops[0]}")

    def _hold_for_the_drive(self) -> None:
        self._holds[DRIVE] = Priority.AUTONOMY
        self._record(DRIVE, "stop", Outcome.ACCEPTED, "halted outside the arbiter")
        self._end_holder("the drive was halted")

    def _resume(self, name: str, halted: bool) -> bool:
        """Lift what ``name`` may lift; returns whether the drive resumes."""
        if not halted and not self._holds:
            self._record(name, "resume", Outcome.IGNORED, "not halted")
            return False
        rank = self._priority[name]
        left = {
            holder: priority
            for holder, priority in self._holds.items()
            if holder != name and priority >= rank
        }
        if left:  # refused: it withdraws its own stop and lifts no other
            withdrawn = self._holds.pop(name, None) is not None
            reason = _held_by(left) + ("; its own stop withdrawn" if withdrawn else "")
            self._refuse(name, "resume", reason)
            return False
        self._holds = {}
        self._record(name, "resume", Outcome.ACCEPTED, "resumed")
        return halted

    def _drive(
        self, commands: Mapping[str, tuple[float, float]], halted: bool, refusal: str
    ) -> tuple[float, float] | None:
        """Give the drive to the right source; returns what to send."""
        if halted:
            for name in commands:
                self._refuse(name, "drive", refusal)
            return None
        holder = self._holder
        if holder is not None and holder not in commands:
            self._end_holder("stopped sending")
            holder = None
        candidates = [name for name in commands if name not in self._forfeited]
        if not candidates:
            self._refuse_all(commands, None)
            return _IDLE
        top = max(self._priority[name] for name in candidates)
        tied = sorted(
            (name for name in candidates if self._priority[name] == top),
            key=self._order.__getitem__,
        )
        changed = [
            name for name in tied if name != holder and self._last.get(name) != commands[name]
        ]
        if changed:
            chosen = changed[-1]
        elif holder in tied:
            chosen = holder
        else:
            chosen = tied[-1]
        if chosen != holder:
            if (
                holder is not None
                and self._priority[holder] == top
                and self._last.get(holder) == commands[holder]
            ):
                self._forfeited[holder] = chosen  # lost to a peer's edge, asking the same
            self._end_holder(f"taken by {chosen}")
            taken = "took the drive" if holder is None else f"took the drive from {holder}"
            self._record(chosen, "drive", Outcome.ACCEPTED, taken)
            self._holder = chosen
        self._refuse_all(commands, chosen)
        return commands[chosen]

    def _refuse_all(self, commands: Mapping[str, tuple[float, float]], chosen: str | None) -> None:
        """Refuse every source asking for the drive but ``chosen`` (None: only forfeited sources
        asked), saying why."""
        holds = "" if chosen is None else f"{chosen} ({self._priority[chosen].name.lower()})"
        for name in commands:
            if name == chosen:
                continue
            if name in self._forfeited:
                peer = self._forfeited[name]
                self._refuse(name, "drive", f"forfeited to {peer}: a new command takes it back")
            else:
                self._refuse(name, "drive", f"{holds} holds the drive")


class ArbiterStep:
    """A robot step that steps its sources and lets an :class:`Arbiter` command the drive (see the
    module docstring).

    Args:
        sources: By name, each source's priority and step, in the order they are stepped.

    Raises:
        ValueError: What :class:`Arbiter` refuses.
    """

    def __init__(self, sources: Mapping[str, tuple[Priority, RobotStep]]) -> None:
        self._steps = {name: step for name, (_, step) in sources.items()}
        self._arbiter = Arbiter({name: priority for name, (priority, _) in sources.items()})

    @property
    def arbiter(self) -> Arbiter:
        """The arbiter: read its :meth:`~Arbiter.decisions` (its ticks are this step's)."""
        return self._arbiter

    def step(self, now_ns: int, sensors: Sensors) -> Outputs:
        """Step every source, then return the arbiter's halt, resume and command with the sources'
        lights, actuators and sound."""
        requests = [(name, step.step(now_ns, sensors)) for name, step in self._steps.items()]
        lights: dict[str, Pattern | bool] = {}
        actuators: dict[str, object] = {}
        sound: Clip | Silence | None = None
        for _, asked in requests:
            lights.update(asked.lights)
            actuators.update(asked.actuators)
            if asked.sound is not None:
                sound = asked.sound
        decided = self._arbiter.tick(now_ns, requests, sensors.drive_halted)
        return replace(decided, lights=lights, actuators=actuators, sound=sound)
