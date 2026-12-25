"""The task executive: a list of tasks run in order over one body, each timed and reported.

An :class:`Executive` is a robot step (:class:`~rl_hardware.runtime.contract.RobotStep`) over a
*body*, the step that does the driving (an exploring step, a localize session), and a list of
:class:`Task`\\ s, each a goal over that body and a test of whether it has been met: not a step. The
body is stepped exactly once every tick, whatever the executive's state, so its sensors are never
read twice in a tick and a change of task cannot count the wheels' travel twice.

**The states** (:class:`ExecutiveState`):

- **RUNNING**: one task at a time. On the task's first tick :meth:`Task.start` sets its goal,
  before the body's step (a result from it ends the task at once: a goal the map refuses); after
  the body's step, :meth:`Task.poll` says whether it has ended. Its first result is kept. The
  body's outputs pass through. A task that succeeds hands over to the next on the next tick; the
  last one ends the list (DONE). A task that fails, or runs out of time, ends it (SAFE), unless its
  result :attr:`~TaskResult.goes_on` (an exploration whose own budget ran out: its map is still of
  use): that task is abandoned and the list goes on as after a success.
- **SAFE**: the rest of the list is skipped and the failed task abandoned (:meth:`Task.abandon`: its
  body lets go of the goal). A failed task whose :attr:`~Task.halt_on_failure` is set (a go-to leg)
  has the executive ask for a halt on that tick only, held as its own stop behind the arbiter (the
  keys' Home or voice's resume lifts it), and command nothing after it. One without (an
  exploration) has it ask for ``(0, 0)`` every tick, as an exploring step that has ended does.
- **DONE**: the body's outputs pass through, as they did while it ran (an exploring step asks for
  ``(0, 0)`` every tick once it has ended).

**Tasks added as the run goes.** :meth:`Executive.append` puts a task at the end of the list; a
list that has ended (DONE, or SAFE after a failure) runs again from it on the next tick, its safe
state left, though nothing the arbiter holds is lifted (a held halt still needs the keys' Home or
voice's resume). :meth:`Executive.replace` ends the running task instead: abandoned if it had
started, reported :attr:`TaskEnd.REPLACED` (``replaced by <name>``), and the new task put in the next
slot and run from this tick, the rest of the list following it. Every report already made keeps its
slot, so ``tasks[report.index - 1]`` is always the task it reports. A list that has ended takes a
replace as an append. A report gives the list's length when it was made, so one made after either
counts more.

**Orders from events.** ``event_tasks`` maps an event's type to a function of the event and the
tasks still to run (the current one first), its :data:`EventTask`, giving an :data:`Order`:
:class:`Append`, :class:`Replace`, or :class:`Refused` with what was asked for and why not, which is
recorded as a :class:`Refusal`; or None when the event asks nothing of the list. Each event of
:attr:`Sensors.events <rl_hardware.runtime.contract.Sensors.events>` of that type is handed to it, in
the events' order, before the tick's step, so the task starts on the event's tick. Two orders on one
tick follow each other: a second replace replaces the first's task, which is reported REPLACED
without a start. **The function decides**, one for each event type and so for each source: the
executive knows nothing of where an order came from or of priority
(:func:`~rl_hardware.runtime.explore.exploring_events`: the viewer's Reset and Insert;
:func:`~rl_hardware.virtual.voice.voice_tasks`: voice's tasks, which replace).

**Timeouts are running time**: each tick that starts with the drive not halted adds the time since
the executive's last tick, so a stop pauses a task and its timeout alike, and a task whose scans have
stopped still runs out of time. Ticks while another source holds the drive count.

Each end is a :class:`TaskReport`, and each refusal a :class:`Refusal`, handed over once each and in
the order they happened by :meth:`Executive.reports`; :func:`task_line` and :func:`refusal_line`
write them as lines of text. :meth:`Executive.finish` reports a list the run cut short.

Standard library, :mod:`rl_hardware.values` and :mod:`rl_hardware.runtime.contract` only: no SLAM.
"""

import enum
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

from rl_hardware.runtime.contract import Outputs, RobotStep, Sensors
from rl_hardware.values import check_positive_int

#: Why a task after a failed one was not run.
SKIPPED_REASON = "an earlier task failed"
#: Why a task the run cut short has no other end.
UNFINISHED_REASON = "the run ended"
_IDLE = Outputs(command=(0.0, 0.0))


class TaskEnd(enum.Enum):
    """How a task ended."""

    SUCCEEDED = "succeeded"
    FAILED = "failed"
    TIMED_OUT = "timed out"
    SKIPPED = "skipped"  # not started: an earlier task failed
    UNFINISHED = "unfinished"  # running, or not started, when the run ended
    REPLACED = "replaced"  # ended, or not started, for a task asked for since (Executive.replace)


@dataclass(frozen=True)
class TaskResult:
    """How a task ended, and why in words (``"reached (53 steps)"``, ``"localization lost"``).
    ``goes_on``: the rest of the list runs after this end though it is no success (the executive's
    own timeout never goes on)."""

    end: TaskEnd
    reason: str
    goes_on: bool = False


class Task(Protocol):
    """A goal over the executive's body, and a test of whether it has been met."""

    @property
    def name(self) -> str:
        """What the task is called in its line: ``"dock"``, ``"room"``."""
        ...

    @property
    def timeout_ns(self) -> int:
        """The most running time the task may take, in nanoseconds (see the module docstring)."""
        ...

    @property
    def halt_on_failure(self) -> bool:
        """Whether the task's failure halts the drive (SAFE); otherwise the executive asks for
        ``(0, 0)`` from then on."""
        ...

    def start(self, now_ns: int) -> TaskResult | None:
        """Set the goal, on the task's first tick, before the body's step; a result ends the task
        at once."""
        ...

    def poll(self) -> TaskResult | None:
        """After the body's step: how the task ended, or None while it runs."""
        ...

    def abandon(self) -> None:
        """The task ended without succeeding, or the run ended first: let the body go idle."""
        ...


@dataclass(frozen=True)
class TaskReport:
    """One task's end.

    Attributes:
        index: Its place in the list, from 1.
        count: How many tasks the list holds.
        name: The task's name.
        result: How it ended.
        started_ns: The tick it started on; None for a task never started.
        ended_ns: The tick it ended on, or the run's end.
    """

    index: int
    count: int
    name: str
    result: TaskResult
    started_ns: int | None
    ended_ns: int


@dataclass(frozen=True)
class Refusal:
    """A task asked for and refused by the event's function (:class:`Refused`), at the tick
    ``time_ns``: ``what`` was asked for (``"go to kitchen"``), and ``reason`` why not."""

    time_ns: int
    what: str
    reason: str


def task_line(source: str, report: TaskReport) -> str:
    """``report`` as one line, time first, under the arbiter source's name ``source``:
    ``   5.20 s  go_to task 1 of 3 (dock) succeeded: reached (53 steps)``."""
    return (
        f"{report.ended_ns / 1e9:7.2f} s  {source} task {report.index} of {report.count} "
        f"({report.name}) {report.result.end.value}: {report.result.reason}"
    )


def refusal_line(source: str, refusal: Refusal) -> str:
    """``refusal`` as one line, time first, under the arbiter source's name ``source``:
    ``   3.20 s  explore refused go to kitchen: no place named kitchen``."""
    return f"{refusal.time_ns / 1e9:7.2f} s  {source} refused {refusal.what}: {refusal.reason}"


@dataclass(frozen=True)
class Append:
    """Put ``task`` at the end of the list (:meth:`Executive.append`)."""

    task: Task


@dataclass(frozen=True)
class Replace:
    """End the running task for ``task`` (:meth:`Executive.replace`)."""

    task: Task


@dataclass(frozen=True)
class Refused:
    """Change nothing, and record that ``what`` was asked for and why not (``reason``)."""

    what: str
    reason: str


#: What an event asks of the list.
type Order = Append | Replace | Refused

#: What an event asks of the list: given the event and the tasks still to run (the current one
#: first), an :data:`Order`, or None for nothing.
EventTask = Callable[[object, tuple[Task, ...]], Order | None]


class ExecutiveState(enum.Enum):
    """Where the executive stands (see the module docstring)."""

    RUNNING = "running"
    SAFE = "safe"
    DONE = "done"


class Executive:
    """Runs ``tasks`` in order over ``body`` (see the module docstring).

    Args:
        body: The step that drives, stepped once every tick.
        tasks: The goals, in order.
        event_tasks: For an event's type, what it adds to the list (:data:`EventTask`); None for
            none.

    Raises:
        ValueError: No task, or a task whose timeout is not a positive whole number.
    """

    def __init__(
        self,
        body: RobotStep,
        tasks: Sequence[Task],
        *,
        event_tasks: Mapping[type, EventTask] | None = None,
    ) -> None:
        if not tasks:
            raise ValueError("The executive needs at least one task.")
        for task in tasks:
            _check_timeout(task)
        self._body = body
        self._tasks = list(tasks)
        self._event_tasks = dict(event_tasks or {})
        self._halts = False  # the failed task's halt_on_failure, once SAFE
        self._state = ExecutiveState.RUNNING
        self._index = 0
        self._started_ns: int | None = None  # the current task's first tick
        self._running_ns = 0
        self._finished = False  # finish() was called: the run is over
        self._last_ns: int | None = None
        self._entered_safe = False
        self._records: list[TaskReport | Refusal] = []  # in the order they happened
        self._handed = 0

    @property
    def state(self) -> ExecutiveState:
        """Where the executive stands."""
        return self._state

    @property
    def ended(self) -> bool:
        """Whether the list has ended: done, or safe after a failure."""
        return self._state is not ExecutiveState.RUNNING

    @property
    def current(self) -> Task | None:
        """The task running, or None once the list has ended."""
        return self._tasks[self._index] if self._state is ExecutiveState.RUNNING else None

    @property
    def tasks(self) -> tuple[Task, ...]:
        """The list, appended tasks included."""
        return tuple(self._tasks)

    @property
    def remaining(self) -> tuple[Task, ...]:
        """The tasks still to run, the current one first; none once the list has ended."""
        if self._state is not ExecutiveState.RUNNING:
            return ()
        return tuple(self._tasks[self._index :])

    def append(self, task: Task) -> None:
        """Put ``task`` at the end of the list; a list that has ended runs again from it (see the
        module docstring).

        Raises:
            ValueError: A timeout that is not a positive whole number; the list is unchanged.
            RuntimeError: :meth:`finish` was called: the run is over.
        """
        self._check_open()
        _check_timeout(task)
        self._tasks.append(task)
        if self._state is not ExecutiveState.RUNNING:
            self._state = ExecutiveState.RUNNING
            self._index = len(self._tasks) - 1
            self._halts = self._entered_safe = False

    def replace(self, task: Task, now_ns: int) -> None:
        """End the running task for ``task`` on the tick ``now_ns`` (see the module docstring);
        once the list has ended, :meth:`append` it.

        Raises:
            ValueError: A timeout that is not a positive whole number; the list is unchanged.
            RuntimeError: :meth:`finish` was called: the run is over.
        """
        self._check_open()
        _check_timeout(task)
        if self._state is not ExecutiveState.RUNNING:
            self.append(task)
            return
        if self._started_ns is not None:
            self._tasks[self._index].abandon()
        replaced = TaskResult(TaskEnd.REPLACED, f"replaced by {task.name}")
        self._report(self._index, replaced, self._started_ns, now_ns)
        self._index += 1
        self._tasks.insert(self._index, task)
        self._started_ns = None

    @property
    def results(self) -> tuple[TaskReport, ...]:
        """Every task report so far, in order."""
        return tuple(record for record in self._records if isinstance(record, TaskReport))

    @property
    def refusals(self) -> tuple[Refusal, ...]:
        """Every refusal so far, in order."""
        return tuple(record for record in self._records if isinstance(record, Refusal))

    def reports(self) -> list[TaskReport | Refusal]:
        """The task reports and refusals since the last call, in the order they happened."""
        new = self._records[self._handed :]
        self._handed = len(self._records)
        return new

    def step(self, now_ns: int, sensors: Sensors) -> Outputs:
        """This tick's outputs (see the module docstring)."""
        elapsed = 0 if self._last_ns is None else now_ns - self._last_ns
        self._last_ns = now_ns
        for event in sensors.events:
            make = self._event_tasks.get(type(event))
            order = None if make is None else make(event, self.remaining)
            match order:
                case Append(task=task):
                    self.append(task)
                case Replace(task=task):
                    self.replace(task, now_ns)
                case Refused(what=what, reason=reason):
                    self._records.append(Refusal(now_ns, what, reason))
        result = None
        if self._state is ExecutiveState.RUNNING:
            if self._started_ns is None:
                self._started_ns, self._running_ns = now_ns, 0
                result = self._tasks[self._index].start(now_ns)
            elif not sensors.drive_halted:
                self._running_ns += elapsed
        outputs = self._body.step(now_ns, sensors)
        if self._state is ExecutiveState.RUNNING:
            if result is None:
                result = self._poll(self._tasks[self._index])
            if result is not None:
                self._end(result, now_ns)
        if self._state is ExecutiveState.SAFE:
            return self._safe()
        return outputs

    def finish(self, now_ns: int) -> None:
        """The run has ended: the running task and those not started are reported
        :attr:`TaskEnd.UNFINISHED`, the running one abandoned. Once; nothing after the list ended.
        Nothing can be appended or replaced after it."""
        self._finished = True
        if self._state is not ExecutiveState.RUNNING:
            return
        if self._started_ns is not None:
            self._tasks[self._index].abandon()
        unfinished = TaskResult(TaskEnd.UNFINISHED, UNFINISHED_REASON)
        self._report(self._index, unfinished, self._started_ns, now_ns)
        for index in range(self._index + 1, len(self._tasks)):
            self._report(index, unfinished, None, now_ns)
        self._state = ExecutiveState.DONE

    def _check_open(self) -> None:
        if self._finished:
            raise RuntimeError("the executive has finished: the run is over")

    def _poll(self, task: Task) -> TaskResult | None:
        result = task.poll()
        if result is None and self._running_ns >= task.timeout_ns:
            result = TaskResult(
                TaskEnd.TIMED_OUT, f"not done after {task.timeout_ns / 1e9:g} s of running time"
            )
        return result

    def _end(self, result: TaskResult, now_ns: int) -> None:
        """The current task has ended with ``result`` on the tick ``now_ns``."""
        self._report(self._index, result, self._started_ns, now_ns)
        self._started_ns = None
        if result.end is TaskEnd.SUCCEEDED or result.goes_on:
            if result.end is not TaskEnd.SUCCEEDED:
                self._tasks[self._index].abandon()
            self._index += 1
            if self._index == len(self._tasks):
                self._state = ExecutiveState.DONE
            return
        failed = self._tasks[self._index]
        failed.abandon()
        self._halts = failed.halt_on_failure
        skipped = TaskResult(TaskEnd.SKIPPED, SKIPPED_REASON)
        for index in range(self._index + 1, len(self._tasks)):
            self._report(index, skipped, None, now_ns)
        self._state = ExecutiveState.SAFE

    def _report(self, index: int, result: TaskResult, started_ns: int | None, now_ns: int) -> None:
        task = self._tasks[index]
        self._records.append(
            TaskReport(index + 1, len(self._tasks), task.name, result, started_ns, now_ns)
        )

    def _safe(self) -> Outputs:
        if not self._halts:
            return _IDLE
        if self._entered_safe:
            return Outputs()
        self._entered_safe = True
        return Outputs(halt=True)


def _check_timeout(task: Task) -> None:
    check_positive_int(f"Task {task.name!r}", "timeout_ns", task.timeout_ns)
