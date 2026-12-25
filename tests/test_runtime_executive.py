"""rl_hardware.runtime.executive: the task executive, a state machine over one body (an exploring
step, a localize session) with tasks as goals over it: it runs them in order, times each on the
robot's running time, and after a failure enters its safe state; :func:`task_line` writes each end.
Pure: a fake body and fake tasks, no SLAM."""

import pytest

from rl_hardware.runtime import Outputs, Sensors
from rl_hardware.runtime.arbiter import ArbiterStep, Priority
from rl_hardware.runtime.executive import (
    Append,
    Executive,
    ExecutiveState,
    Refusal,
    Refused,
    Replace,
    TaskEnd,
    TaskReport,
    TaskResult,
    refusal_line,
    task_line,
)

MS = 1_000_000
TICK = 100 * MS
GO = Outputs(command=(0.2, 0.0))
IDLE = Outputs(command=(0.0, 0.0))
RUNNING = Sensors()
HALTED = Sensors(drive_halted=True)
DONE_OK = TaskResult(TaskEnd.SUCCEEDED, "reached")
FAILED = TaskResult(TaskEnd.FAILED, "no path")


class Body:
    """Counts its steps per tick and returns ``outputs``."""

    def __init__(self, outputs=GO):
        self.outputs = outputs
        self.ticks: list[int] = []

    def step(self, now_ns, sensors):
        self.ticks.append(now_ns)
        return self.outputs


class Task:
    """Ends with ``result`` once polled ``after`` times (never with None); ``start`` may end it."""

    def __init__(
        self, name, result=DONE_OK, after=1, timeout_ns=10_000 * MS, start=None, halts=True
    ):
        self.name = name
        self.timeout_ns = timeout_ns
        self.halt_on_failure = halts
        self.result = result
        self.after = after
        self.start_result = start
        self.started: list[int] = []
        self.polls = 0
        self.abandoned = 0

    def start(self, now_ns):
        self.started.append(now_ns)
        return self.start_result

    def poll(self):
        self.polls += 1
        if self.after is not None and self.polls >= self.after:
            return self.result
        return None

    def abandon(self):
        self.abandoned += 1


def run(executive, ticks, sensors=RUNNING, start=0):
    """Step ``executive`` every tick; its outputs."""
    return [executive.step(start + k * TICK, sensors) for k in range(ticks)]


def ends(executive):
    return [(report.name, report.result.end) for report in executive.results]


# --- Order and reports ----------------------------------------------------------------------------


def test_tasks_run_in_order_each_starting_the_tick_after_the_last_succeeded():
    first, second = Task("a", after=2), Task("b", after=1)
    executive = Executive(Body(), [first, second])
    run(executive, 5)
    assert first.started == [0] and second.started == [2 * TICK]
    assert ends(executive) == [("a", TaskEnd.SUCCEEDED), ("b", TaskEnd.SUCCEEDED)]
    assert executive.state is ExecutiveState.DONE and executive.current is None


def test_a_report_carries_where_the_task_stands_in_the_list_its_result_and_times():
    executive = Executive(Body(), [Task("a", after=3), Task("b")])
    run(executive, 5)
    first, second = executive.results
    assert first == TaskReport(1, 2, "a", DONE_OK, 0, 2 * TICK)
    assert second == TaskReport(2, 2, "b", DONE_OK, 3 * TICK, 3 * TICK)


def test_reports_hands_over_each_report_once():
    executive = Executive(Body(), [Task("a"), Task("b", after=None)])
    run(executive, 2)
    assert [r.name for r in executive.reports()] == ["a"]
    assert executive.reports() == []
    assert [r.name for r in executive.results] == ["a"]


@pytest.mark.parametrize(("result", "state"), [(DONE_OK, "done"), (FAILED, "safe")])
def test_the_list_has_ended_once_done_or_safe(result, state):
    executive = Executive(Body(), [Task("a", result=result, after=2)])
    executive.step(0, RUNNING)
    assert not executive.ended
    executive.step(TICK, RUNNING)
    assert executive.ended and executive.state.value == state


def test_the_current_task_is_the_one_running():
    first = Task("a", after=2)
    executive = Executive(Body(), [first, Task("b", after=None)])
    executive.step(0, RUNNING)
    assert executive.current is first and executive.state is ExecutiveState.RUNNING


@pytest.mark.parametrize("states", ["running", "change", "safe", "done"])
def test_the_body_is_stepped_exactly_once_every_tick(states):
    tasks = {
        "running": [Task("a", after=None)],
        "change": [Task("a"), Task("b"), Task("c")],
        "safe": [Task("a", result=FAILED), Task("b")],
        "done": [Task("a")],
    }[states]
    body = Body()
    executive = Executive(body, tasks)
    run(executive, 6)
    assert body.ticks == [k * TICK for k in range(6)]


def test_a_task_whose_start_gives_a_result_ends_on_that_tick():
    refused = Task("a", start=TaskResult(TaskEnd.FAILED, "the map refuses the place (off_map)"))
    executive = Executive(Body(), [refused, Task("b")])
    executive.step(0, RUNNING)
    assert refused.polls == 0
    assert ends(executive)[0] == ("a", TaskEnd.FAILED)
    assert executive.state is ExecutiveState.SAFE


def test_a_result_latches_when_the_task_would_report_none_later():
    class Flicker(Task):
        def poll(self):
            self.polls += 1
            return FAILED if self.polls == 1 else None

    executive = Executive(Body(), [Flicker("a"), Task("b")])
    run(executive, 3)
    assert ends(executive) == [("a", TaskEnd.FAILED), ("b", TaskEnd.SKIPPED)]


def test_the_outputs_of_the_body_pass_through_while_running_and_once_done():
    executive = Executive(Body(), [Task("a", after=2)])
    assert run(executive, 4) == [GO] * 4


# --- The safe state -------------------------------------------------------------------------------


def test_a_failure_halts_once_skips_the_rest_and_abandons_the_task():
    failing, rest = Task("a", result=FAILED, after=2), Task("b")
    executive = Executive(Body(), [failing, rest])
    outputs = run(executive, 5)
    assert outputs[:2] == [GO, Outputs(halt=True)]
    assert outputs[2:] == [Outputs()] * 3, "nothing commanded once safe"
    assert executive.state is ExecutiveState.SAFE
    assert failing.abandoned == 1 and rest.started == []
    assert executive.results[1] == TaskReport(
        2, 2, "b", TaskResult(TaskEnd.SKIPPED, "an earlier task failed"), None, TICK
    )


def test_without_the_halt_a_failure_asks_for_zero_every_tick_and_skips_the_rest():
    executive = Executive(Body(), [Task("a", result=FAILED, halts=False), Task("b")])
    outputs = run(executive, 3)
    assert outputs == [Outputs(command=(0.0, 0.0))] * 3
    assert ends(executive) == [("a", TaskEnd.FAILED), ("b", TaskEnd.SKIPPED)]


@pytest.mark.parametrize(
    ("halts", "after_failure"),
    [((False, True), [Outputs(halt=True), Outputs()]), ((True, False), [IDLE, IDLE])],
    ids=["a leg after an exploration", "an exploration after a leg"],
)
def test_the_safe_state_is_the_one_the_failed_task_asks_for(halts, after_failure):
    first, second = Task("a", halts=halts[0]), Task("b", result=FAILED, halts=halts[1])
    executive = Executive(Body(), [first, second])
    outputs = run(executive, 4)
    assert outputs[1:3] == after_failure, "b fails on its first tick, the second"


def test_a_result_that_goes_on_hands_over_to_the_next_task_as_a_success_does():
    """An exploration whose own budget ran out has a map the legs can still use."""
    budget = TaskResult(TaskEnd.TIMED_OUT, "the explorer's budget ran out", goes_on=True)
    first, second = Task("a", result=budget), Task("b", after=2)
    executive = Executive(Body(), [first, second])
    outputs = run(executive, 4)
    assert outputs == [GO] * 4, "neither a halt nor (0, 0)"
    assert ends(executive) == [("a", TaskEnd.TIMED_OUT), ("b", TaskEnd.SUCCEEDED)]
    assert first.abandoned == 1, "a task that did not succeed lets go of its goal"
    assert second.started == [TICK] and executive.state is ExecutiveState.DONE


def test_the_last_task_going_on_ends_the_list_done():
    budget = TaskResult(TaskEnd.TIMED_OUT, "the explorer's budget ran out", goes_on=True)
    executive = Executive(Body(), [Task("a", result=budget)])
    assert run(executive, 2) == [GO, GO]
    assert executive.state is ExecutiveState.DONE


def test_the_executives_own_timeout_never_goes_on():
    executive = Executive(Body(), [Task("a", after=None, timeout_ns=TICK), Task("b")])
    run(executive, 3)
    assert ends(executive) == [("a", TaskEnd.TIMED_OUT), ("b", TaskEnd.SKIPPED)]
    assert executive.state is ExecutiveState.SAFE


def test_the_last_task_failing_enters_the_safe_state_too():
    executive = Executive(Body(), [Task("a", result=FAILED)])
    assert run(executive, 2) == [Outputs(halt=True), Outputs()]
    assert executive.state is ExecutiveState.SAFE


# --- Timeouts -------------------------------------------------------------------------------------


def test_a_task_times_out_at_exactly_its_timeout_of_running_time():
    slow = Task("a", after=None, timeout_ns=3 * TICK)
    executive = Executive(Body(), [slow])
    run(executive, 3)
    assert executive.results == ()
    executive.step(3 * TICK, RUNNING)
    (report,) = executive.results
    assert report.result == TaskResult(TaskEnd.TIMED_OUT, "not done after 0.3 s of running time")
    assert report.ended_ns == 3 * TICK and slow.abandoned == 1


def test_each_task_counts_its_running_time_from_its_own_start():
    first = Task("a", after=3, timeout_ns=3 * TICK)  # succeeds at 0.2 s, 0.2 s of running time
    second = Task("b", after=None, timeout_ns=3 * TICK)  # starts at 0.3 s
    executive = Executive(Body(), [first, second])
    run(executive, 6)
    assert ends(executive) == [("a", TaskEnd.SUCCEEDED)], "b has run 0.2 s of its own"
    executive.step(6 * TICK, RUNNING)
    assert ends(executive) == [("a", TaskEnd.SUCCEEDED), ("b", TaskEnd.TIMED_OUT)]
    assert executive.results[1].ended_ns == 6 * TICK


def test_halted_ticks_are_not_running_time():
    slow = Task("a", after=None, timeout_ns=3 * TICK)
    executive = Executive(Body(), [slow])
    executive.step(0, RUNNING)
    run(executive, 10, HALTED, start=TICK)  # a stop: the task waits
    assert executive.results == ()
    run(executive, 2, RUNNING, start=11 * TICK)
    assert executive.results == ()
    executive.step(13 * TICK, RUNNING)
    assert ends(executive) == [("a", TaskEnd.TIMED_OUT)]


def test_running_time_is_the_time_since_the_executives_last_tick_however_long():
    executive = Executive(Body(), [Task("a", after=None, timeout_ns=500 * MS)])
    executive.step(0, RUNNING)
    executive.step(499 * MS, RUNNING)
    assert executive.results == ()
    executive.step(500 * MS, RUNNING)
    assert ends(executive) == [("a", TaskEnd.TIMED_OUT)]


def test_a_task_that_succeeds_on_its_timeouts_tick_succeeded():
    executive = Executive(Body(), [Task("a", after=2, timeout_ns=TICK)])
    run(executive, 2)
    assert ends(executive) == [("a", TaskEnd.SUCCEEDED)]


# --- The run's end --------------------------------------------------------------------------------


def test_finish_reports_the_running_task_and_the_rest_unfinished():
    running, rest = Task("a", after=None), Task("b")
    executive = Executive(Body(), [running, rest])
    run(executive, 2)
    executive.finish(5 * TICK)
    assert executive.results == (
        TaskReport(1, 2, "a", TaskResult(TaskEnd.UNFINISHED, "the run ended"), 0, 5 * TICK),
        TaskReport(2, 2, "b", TaskResult(TaskEnd.UNFINISHED, "the run ended"), None, 5 * TICK),
    )
    assert running.abandoned == 1
    executive.finish(6 * TICK)
    assert len(executive.results) == 2, "once"


def test_finish_after_the_list_ended_reports_nothing():
    executive = Executive(Body(), [Task("a")])
    run(executive, 2)
    executive.finish(3 * TICK)
    assert ends(executive) == [("a", TaskEnd.SUCCEEDED)]


def test_finish_before_the_first_tick_reports_every_task_unfinished():
    executive = Executive(Body(), [Task("a"), Task("b")])
    executive.finish(0)
    assert ends(executive) == [("a", TaskEnd.UNFINISHED), ("b", TaskEnd.UNFINISHED)]


# --- Tasks added as the run goes (Reset, Insert; tasks from voice) --------------------------------


def test_a_task_appended_once_done_runs_from_the_next_tick():
    executive = Executive(Body(), [Task("dock")])
    run(executive, 2)
    assert executive.state is ExecutiveState.DONE
    room = Task("room")
    executive.append(room)
    assert executive.state is ExecutiveState.RUNNING and executive.current is room
    run(executive, 2, start=2 * TICK)
    assert room.started == [2 * TICK]
    assert ends(executive) == [("dock", TaskEnd.SUCCEEDED), ("room", TaskEnd.SUCCEEDED)]
    assert [(r.index, r.count) for r in executive.results] == [(1, 1), (2, 2)], (
        "a report keeps the list's length when it was made"
    )


def test_a_task_appended_in_the_safe_state_runs_and_a_new_failure_halts_again():
    executive = Executive(Body(), [Task("dock", FAILED), Task("desk")])
    assert run(executive, 2) == [Outputs(halt=True), Outputs()]
    room = Task("room", FAILED, after=2)
    executive.append(room)
    assert run(executive, 3, start=2 * TICK) == [GO, Outputs(halt=True), Outputs()], (
        "the body drives again; the new failure halts once more"
    )
    assert ends(executive) == [
        ("dock", TaskEnd.FAILED),
        ("desk", TaskEnd.SKIPPED),
        ("room", TaskEnd.FAILED),
    ]


def test_a_task_appended_while_running_waits_for_the_rest():
    first, second = Task("dock", after=2), Task("desk")
    executive = Executive(Body(), [first, second])
    run(executive, 1)
    room = Task("room")
    executive.append(room)
    assert executive.current is first and executive.remaining == (first, second, room)
    run(executive, 4, start=TICK)
    assert [name for name, _ in ends(executive)] == ["dock", "desk", "room"]


def test_nothing_remains_once_the_list_has_ended():
    executive = Executive(Body(), [Task("dock", FAILED), Task("desk")])
    assert executive.remaining == tuple(executive.tasks)
    run(executive, 1)
    assert executive.remaining == ()


def test_an_appended_task_whose_timeout_is_not_a_positive_whole_number_is_refused():
    executive = Executive(Body(), [Task("dock")])
    with pytest.raises(ValueError, match="timeout_ns"):
        executive.append(Task("room", timeout_ns=0))
    assert len(executive.tasks) == 1


def test_nothing_is_appended_once_the_run_has_finished():
    """The list ended by :meth:`Executive.finish` (the run is over), not by its last task."""
    executive = Executive(Body(), [Task("dock", after=5)])
    run(executive, 1)
    executive.finish(TICK)
    with pytest.raises(RuntimeError, match="finished"):
        executive.append(Task("room"))
    assert len(executive.tasks) == 1 and executive.state is ExecutiveState.DONE


class Asked:
    """An event a test posts."""


def test_an_event_appends_the_task_its_factory_gives_and_it_starts_on_that_tick():
    given, room = [], Task("room")
    first = Task("dock", after=None)

    def factory(event, remaining):
        given.append((event, remaining))
        return Append(room)

    executive = Executive(Body(), [first], event_tasks={Asked: factory})
    run(executive, 1)
    asked = Asked()
    executive.step(TICK, Sensors(events=(asked, "a key")))
    assert given == [(asked, (first,))], "called with what is still to run, the current first"
    assert executive.remaining == (first, room)
    done = Executive(Body(), [Task("dock")], event_tasks={Asked: factory})
    run(done, 1)
    done.step(TICK, Sensors(events=(Asked(),)))
    assert room.started == [TICK], "appended before the step, so started on the event's tick"


def test_a_factory_that_gives_nothing_appends_nothing():
    executive = Executive(
        Body(), [Task("dock")], event_tasks={Asked: lambda event, remaining: None}
    )
    run(executive, 1)
    executive.step(TICK, Sensors(events=(Asked(),)))
    assert executive.state is ExecutiveState.DONE and len(executive.tasks) == 1


# --- Orders: replace and refuse ------------------------------------------------------------------


def test_replace_abandons_the_running_task_reports_it_replaced_and_runs_the_new_one_at_once():
    first, rest = Task("room", after=None), Task("desk")
    executive = Executive(Body(), [first, rest])
    run(executive, 2)
    dock = Task("dock", after=2)
    executive.replace(dock, 2 * TICK)
    assert first.abandoned == 1, "the running task lets go of its goal"
    assert executive.current is dock and executive.remaining == (dock, rest), "the rest follows"
    [report] = executive.reports()
    assert (report.index, report.name, report.result.end) == (1, "room", TaskEnd.REPLACED)
    assert report.result.reason == "replaced by dock"
    assert (report.started_ns, report.ended_ns) == (0, 2 * TICK)
    run(executive, 4, start=2 * TICK)
    assert dock.started == [2 * TICK], "started on the replace's tick"
    assert ends(executive) == [
        ("room", TaskEnd.REPLACED),
        ("dock", TaskEnd.SUCCEEDED),
        ("desk", TaskEnd.SUCCEEDED),
    ]


def test_the_replacing_task_takes_the_next_slot_so_every_report_names_its_own_task():
    """The command line maps a report to its task by ``tasks[report.index - 1]``."""
    executive = Executive(Body(), [Task("room", after=None), Task("desk")])
    run(executive, 1)
    executive.replace(Task("dock"), TICK)
    run(executive, 3, start=TICK)
    assert [t.name for t in executive.tasks] == ["room", "dock", "desk"]
    for report in executive.results:
        assert executive.tasks[report.index - 1].name == report.name, report


def test_a_task_replaced_before_it_started_is_not_abandoned_and_has_no_start():
    first = Task("room", after=None)
    executive = Executive(Body(), [first])
    executive.replace(Task("dock"), 0)
    assert first.abandoned == 0 and first.started == []
    [report] = executive.results
    assert report.result.end is TaskEnd.REPLACED and report.started_ns is None


def test_two_replaces_on_one_tick_the_later_wins_and_the_earlier_never_starts():
    executive = Executive(Body(), [Task("room", after=None)])
    run(executive, 1)
    desk, dock = Task("desk"), Task("dock")
    executive.replace(desk, TICK)
    executive.replace(dock, TICK)
    run(executive, 1, start=TICK)
    assert desk.started == [] and dock.started == [TICK]
    assert ends(executive)[:2] == [("room", TaskEnd.REPLACED), ("desk", TaskEnd.REPLACED)]
    assert executive.results[1].started_ns is None
    assert executive.results[1].result.reason == "replaced by dock"


@pytest.mark.parametrize("first", [Task("dock"), Task("dock", FAILED)], ids=["done", "safe"])
def test_replace_once_the_list_has_ended_runs_the_task_as_an_append(first):
    executive = Executive(Body(), [first])
    run(executive, 2)
    room = Task("room")
    executive.replace(room, 2 * TICK)
    assert executive.current is room
    assert [r.result.end for r in executive.results] == [first.result.end], "nothing replaced"
    run(executive, 2, start=2 * TICK)
    assert room.started == [2 * TICK] and ends(executive)[-1] == ("room", TaskEnd.SUCCEEDED)


def test_nothing_is_replaced_once_the_run_has_finished():
    executive = Executive(Body(), [Task("dock", after=None)])
    run(executive, 1)
    executive.finish(TICK)
    with pytest.raises(RuntimeError, match="finished"):
        executive.replace(Task("room"), TICK)


def test_a_replacing_task_whose_timeout_is_not_a_positive_whole_number_is_refused():
    first = Task("dock", after=None)
    executive = Executive(Body(), [first])
    run(executive, 1)
    with pytest.raises(ValueError, match="timeout_ns"):
        executive.replace(Task("room", timeout_ns=0), TICK)
    assert executive.current is first and first.abandoned == 0 and executive.results == ()


def test_an_event_s_replace_order_replaces_and_its_refused_order_is_recorded_in_order():
    first = Task("room", after=None)
    dock = Task("dock", after=None)
    orders = iter([Refused("explore", "an exploration is running or waiting"), Replace(dock)])
    executive = Executive(
        Body(), [first], event_tasks={Asked: lambda event, remaining: next(orders)}
    )
    run(executive, 1)
    executive.step(TICK, Sensors(events=(Asked(), Asked())))
    assert executive.current is dock and dock.started == [TICK]
    records = executive.reports()
    assert records == [
        Refusal(TICK, "explore", "an exploration is running or waiting"),
        TaskReport(1, 1, "room", TaskResult(TaskEnd.REPLACED, "replaced by dock"), 0, TICK),
    ], "one stream, in the order they happened"
    assert executive.refusals == (records[0],)
    assert executive.results == (records[1],), "results hold the task reports only"


def test_a_refused_order_leaves_the_list_as_it_was():
    first = Task("room", after=None)
    executive = Executive(
        Body(), [first], event_tasks={Asked: lambda event, remaining: Refused("go to x", "no")}
    )
    run(executive, 1)
    executive.step(TICK, Sensors(events=(Asked(),)))
    assert executive.tasks == (first,) and executive.current is first and first.abandoned == 0


def test_a_task_replacing_on_a_halted_tick_starts_but_does_not_run_its_time():
    """A voice task heard with a stop: taken, and paused under the stop as any task is."""
    dock = Task("dock", after=None, timeout_ns=3 * TICK)
    executive = Executive(
        Body(), [Task("room", after=None)], event_tasks={Asked: lambda e, r: Replace(dock)}
    )
    run(executive, 1)
    executive.step(TICK, Sensors(events=(Asked(),), drive_halted=True))
    run(executive, 10, sensors=HALTED, start=2 * TICK)
    assert dock.started == [TICK] and executive.current is dock, "no running time while halted"
    run(executive, 4, start=12 * TICK)
    assert ends(executive)[-1] == ("dock", TaskEnd.TIMED_OUT)


def test_a_refusal_line_names_the_source_what_was_refused_and_why():
    refusal = Refusal(3_200 * MS, "go to kitchen", "no place named kitchen")
    assert refusal_line("explore", refusal) == (
        "   3.20 s  explore refused go to kitchen: no place named kitchen"
    )


def test_a_replaced_task_s_line_says_by_what():
    report = TaskReport(1, 2, "room", TaskResult(TaskEnd.REPLACED, "replaced by desk"), 0, 5 * TICK)
    assert task_line("explore", report) == (
        "   0.50 s  explore task 1 of 2 (room) replaced: replaced by desk"
    )


# --- Refusals -------------------------------------------------------------------------------------


def test_an_empty_task_list_is_refused():
    with pytest.raises(ValueError, match="at least one task"):
        Executive(Body(), [])


@pytest.mark.parametrize("timeout_ns", [0, -1, 1.5])
def test_a_timeout_that_is_not_a_positive_whole_number_is_refused(timeout_ns):
    with pytest.raises(ValueError, match="timeout_ns"):
        Executive(Body(), [Task("a", timeout_ns=timeout_ns)])


# --- Lines ----------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("result", "line"),
    [
        (
            TaskResult(TaskEnd.SUCCEEDED, "reached (53 steps)"),
            "   5.20 s  go_to task 1 of 3 (dock) succeeded: reached (53 steps)",
        ),
        (
            TaskResult(TaskEnd.TIMED_OUT, "not done after 300 s of running time"),
            "   5.20 s  go_to task 1 of 3 (dock) timed out: not done after 300 s of running time",
        ),
        (
            TaskResult(TaskEnd.SKIPPED, "an earlier task failed"),
            "   5.20 s  go_to task 1 of 3 (dock) skipped: an earlier task failed",
        ),
    ],
)
def test_a_task_line_names_the_source_the_task_and_how_it_ended(result, line):
    report = TaskReport(1, 3, "dock", result, 0, 5_200 * MS)
    assert task_line("go_to", report) == line


# --- Behind the arbiter ---------------------------------------------------------------------------


class Keys:
    """Stops on ``stop_at`` and resumes on ``resume_at`` (tick times)."""

    def __init__(self, stop_at=(), resume_at=()):
        self.stop_at, self.resume_at = set(stop_at), set(resume_at)

    def step(self, now_ns, sensors):
        return Outputs(halt=now_ns in self.stop_at, resume=now_ns in self.resume_at)


def arbitrated(executive, keys, ticks):
    """``executive`` and ``keys`` behind the arbiter, the drive's latch played as a drive would."""
    step = ArbiterStep({"keys": (Priority.USER, keys), "go_to": (Priority.AUTONOMY, executive)})
    halted, sent = False, []
    for k in range(ticks):
        outputs = step.step(k * TICK, Sensors(drive_halted=halted))
        halted = (halted or outputs.halt) and not (outputs.resume and not outputs.halt)
        sent.append((outputs, halted))
    return step, sent


def test_the_safe_states_halt_holds_as_the_executives_until_the_keys_resume():
    executive = Executive(Body(), [Task("a", result=FAILED, after=2), Task("b")])
    step, sent = arbitrated(executive, Keys(resume_at={5 * TICK}), 8)
    assert [halted for _, halted in sent] == [False, True, True, True, True, False, False, False]
    lines = [(d.source, d.kind, d.outcome.value) for d in step.arbiter.decisions()]
    assert ("go_to", "stop", "accepted") in lines
    assert ("keys", "resume", "accepted") in lines
    assert [o.command for o, _ in sent[5:]] == [(0.0, 0.0)] * 3, "idle: nothing drives after Home"


def test_a_stop_pauses_a_task_and_its_timeout_until_the_resume():
    slow = Task("a", after=None, timeout_ns=4 * TICK)
    executive = Executive(Body(), [slow])
    arbitrated(executive, Keys(stop_at={TICK}, resume_at={20 * TICK}), 23)
    assert executive.results == (), "the 19 halted ticks are not running time"
    unstopped = Executive(Body(), [Task("a", after=None, timeout_ns=4 * TICK)])
    arbitrated(unstopped, Keys(), 5)
    assert ends(unstopped) == [("a", TaskEnd.TIMED_OUT)]
