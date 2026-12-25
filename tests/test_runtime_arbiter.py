"""The command arbiter (``rl_hardware.runtime.arbiter``): several step sources, one drive, the priority
stop > safety reflex > user > autonomy, and every refusal recorded with its reason.

Each source is a robot step whose outputs are its request this tick: a command asks for the drive,
``halt`` is a stop and ``resume`` asks for a resume. These run on the pure :class:`Arbiter`, ticked by
hand, and on :class:`ArbiterStep` around recording steps; no clock, no drive.
"""

import pytest

from rl_hardware.audio.microphone import DEFAULT_FORMAT
from rl_hardware.audio.speaker import Clip
from rl_hardware.runtime import Outputs, Sensors
from rl_hardware.runtime.arbiter import (
    DRIVE,
    Arbiter,
    ArbiterStep,
    Decision,
    Outcome,
    Priority,
    decision_line,
)

SOURCES = {
    "explore": Priority.AUTONOMY,
    "keys": Priority.USER,
    "voice": Priority.USER,
    "reflex": Priority.REFLEX,
}
IDLE = (0.0, 0.0)
SLOW = (0.1, 0.0)
FAST = (0.3, 0.0)
TURN = (0.0, 0.5)


def ask(command=None, *, halt=False, resume=False):
    """A source's request: its outputs."""
    return Outputs(command=command, halt=halt, resume=resume)


class Ticks:
    """An arbiter over :data:`SOURCES` (or ``sources``), ticked by hand 100 ms apart."""

    def __init__(self, sources=None):
        self.arbiter = Arbiter(SOURCES if sources is None else sources)
        self.now = 0
        self.halted = False  # what the drive's latch reads, following the arbiter's outputs

    def tick(self, *requests, halted=None):
        """One tick with ``requests`` as ``(source, outputs)`` pairs; the latch follows the outputs
        (a halt sets it, a resume ends it) unless ``halted`` says what it reads."""
        if halted is not None:
            self.halted = halted
        outputs = self.arbiter.tick(self.now, requests, self.halted)
        if outputs.halt:
            self.halted = True
        elif outputs.resume:
            self.halted = False
        self.now += 100_000_000
        return outputs

    def decisions(self):
        """``(source, kind, outcome)`` of each decision since the last call."""
        return [(d.source, d.kind, d.outcome) for d in self.arbiter.decisions()]

    def reasons(self):
        return [(d.source, d.kind, d.outcome, d.reason) for d in self.arbiter.decisions()]


# --- Idle and one source ----------------------------------------------------------------------------


def test_with_nobody_driving_the_arbiter_commands_zero_every_tick():
    ticks = Ticks()
    for _ in range(3):
        assert ticks.tick() == Outputs(command=IDLE), "idle: zero, which feeds the watchdog"
    assert ticks.decisions() == [], "nothing happened"


def test_a_source_alone_gets_the_drive_and_keeps_it_while_it_sends():
    ticks = Ticks()
    assert ticks.tick(("explore", ask(FAST))).command == FAST
    assert ticks.reasons() == [("explore", "drive", Outcome.ACCEPTED, "took the drive")]
    assert ticks.tick(("explore", ask(TURN))).command == TURN, "a new command from the holder"
    assert ticks.decisions() == [], "a holder renewing its drive is not logged"


def test_a_holder_that_stops_sending_lets_the_drive_go_on_that_tick():
    ticks = Ticks()
    ticks.tick(("keys", ask(FAST)))
    ticks.decisions()
    assert ticks.tick(("keys", ask())).command == IDLE, "silence is release, at once"
    assert ticks.reasons() == [("keys", "drive", Outcome.ENDED, "stopped sending")]


# --- A stop wins ------------------------------------------------------------------------------------


def _idle(ticks):
    pass


def _autonomy_holding(ticks):
    ticks.tick(("explore", ask(FAST)))


def _user_holding(ticks):
    ticks.tick(("explore", ask(FAST)), ("keys", ask(SLOW)))


def _already_halted(ticks):
    ticks.tick(("voice", ask(halt=True)))


def _reflex_holding(ticks):
    ticks.tick(("reflex", ask(TURN)))


STATES = {
    "idle": _idle,
    "autonomy holding": _autonomy_holding,
    "user holding": _user_holding,
    "reflex holding": _reflex_holding,
    "already halted": _already_halted,
}


@pytest.mark.parametrize("stopper", ["explore", "keys", "reflex"])
@pytest.mark.parametrize("state", STATES.values(), ids=STATES.keys())
def test_a_stop_from_any_source_halts_on_the_next_tick_from_any_state(state, stopper):
    ticks = Ticks()
    state(ticks)
    others = [(name, ask(FAST)) for name in SOURCES if name != stopper]
    outputs = ticks.tick(*others, (stopper, ask(SLOW, halt=True)))
    assert outputs.halt, "a stop always wins"
    assert outputs.command is None, "nothing is commanded on a stop"
    assert not outputs.resume


@pytest.mark.parametrize("stop_first", [True, False], ids=["stop first", "drive first"])
def test_a_stop_and_a_drive_in_one_tick_the_stop_wins_in_either_order(stop_first):
    ticks = Ticks()
    requests = [("explore", ask(halt=True)), ("reflex", ask(TURN))]
    outputs = ticks.tick(*(requests if stop_first else reversed(requests)))
    assert outputs.halt and outputs.command is None
    refused = [r for r in ticks.reasons() if r[2] is Outcome.REFUSED]
    assert refused == [("reflex", "drive", Outcome.REFUSED, "a stop in the same tick wins")]


def test_a_stop_and_a_resume_in_one_tick_the_stop_wins():
    ticks = Ticks()
    ticks.tick(("explore", ask(halt=True)))
    ticks.decisions()
    outputs = ticks.tick(("keys", ask(resume=True)), ("voice", ask(halt=True)))
    assert outputs.halt and not outputs.resume
    assert ("keys", "resume", Outcome.REFUSED) in ticks.decisions()


def test_a_stop_at_the_end_of_a_long_list_of_sources_still_wins():
    sources = {f"behaviour {k}": Priority.AUTONOMY for k in range(20)}
    ticks = Ticks({**sources, "keys": Priority.USER})
    requests = [(name, ask(FAST)) for name in sources]
    outputs = ticks.tick(("keys", ask(SLOW)), *requests[:-1], (requests[-1][0], ask(halt=True)))
    assert outputs.halt and outputs.command is None


def test_a_stop_ends_the_holders_drive_and_it_must_take_it_again():
    ticks = Ticks()
    ticks.tick(("keys", ask(SLOW)))
    ticks.decisions()
    ticks.tick(("keys", ask(SLOW)), ("voice", ask(halt=True)))
    assert ("keys", "drive", Outcome.ENDED) in ticks.decisions()
    ticks.tick(("voice", ask(resume=True)))
    ticks.decisions()
    assert ticks.tick(("keys", ask(SLOW))).command == SLOW
    assert ticks.decisions() == [("keys", "drive", Outcome.ACCEPTED)], "taken again, as new"


# --- Who may lift a stop ----------------------------------------------------------------------------


def test_an_autonomy_stop_is_lifted_by_the_keys_home():
    ticks = Ticks()
    ticks.tick(("explore", ask(halt=True)))
    outputs = ticks.tick(("keys", ask(resume=True)))
    assert outputs.resume and not outputs.halt, "user ranks above autonomy"
    assert outputs.command == IDLE


def test_a_source_lifts_its_own_stop_even_from_autonomy():
    ticks = Ticks()
    ticks.tick(("explore", ask(halt=True)))
    assert ticks.tick(("explore", ask(resume=True))).resume


def test_a_stop_of_equal_priority_is_not_lifted_by_another_source():
    ticks = Ticks()
    ticks.tick(("voice", ask(halt=True)))
    ticks.decisions()
    outputs = ticks.tick(("keys", ask(SLOW, resume=True)))
    assert not outputs.resume and outputs.command is None, "voice's stop stands"
    assert ticks.reasons() == [
        ("keys", "resume", Outcome.REFUSED, "held by voice (user)"),
        ("keys", "drive", Outcome.REFUSED, "halted"),
    ]
    assert ticks.tick(("voice", ask(resume=True))).resume, "voice lifts its own"


def test_a_higher_priority_source_lifts_a_lower_ones_stop():
    ticks = Ticks()
    ticks.tick(("voice", ask(halt=True)))
    assert ticks.tick(("reflex", ask(resume=True))).resume


def test_autonomy_cannot_lift_a_users_stop():
    ticks = Ticks()
    ticks.tick(("keys", ask(halt=True)))
    ticks.decisions()
    assert not ticks.tick(("explore", ask(resume=True))).resume
    assert ticks.reasons() == [("explore", "resume", Outcome.REFUSED, "held by keys (user)")]


def test_a_stop_while_already_halted_still_holds():
    ticks = Ticks()
    ticks.tick(("voice", ask(halt=True)))
    ticks.decisions()
    ticks.tick(("keys", ask(halt=True)))
    assert ticks.reasons() == [("keys", "stop", Outcome.ACCEPTED, "already halted")]
    assert not ticks.tick(("voice", ask(resume=True))).resume, "the keys' stop still holds"
    assert ticks.tick(("keys", ask(resume=True))).resume, "voice's refused resume withdrew its own"


def test_a_source_that_keeps_stopping_is_recorded_once_until_its_stop_is_lifted():
    """Voice's listener halts on every frame while recognition lags: one line, not one a tick."""
    ticks = Ticks()
    for _ in range(20):
        ticks.tick(("voice", ask(halt=True)))
    assert ticks.reasons() == [("voice", "stop", Outcome.ACCEPTED, "halted")]
    ticks.tick(("keys", ask(halt=True)), ("voice", ask(halt=True)))
    assert ticks.reasons() == [("keys", "stop", Outcome.ACCEPTED, "already halted")], (
        "another source's stop is new"
    )
    ticks.tick(("voice", ask(resume=True)))
    ticks.tick(("keys", ask(resume=True)))
    ticks.decisions()
    ticks.tick(("voice", ask(halt=True)))
    assert ticks.reasons() == [("voice", "stop", Outcome.ACCEPTED, "halted")], (
        "after a resume the same source's stop is recorded again"
    )


def test_a_repeated_stop_on_a_drive_resumed_behind_the_arbiters_back_is_recorded():
    ticks = Ticks()
    ticks.tick(("voice", ask(halt=True)))
    ticks.decisions()
    assert ticks.tick(("voice", ask(halt=True)), halted=False).halt
    assert ticks.reasons() == [("voice", "stop", Outcome.ACCEPTED, "halted")], (
        "the drive was running: this stop halted it"
    )


def test_a_repeated_stop_still_holds_after_its_own_refused_resume():
    ticks = Ticks()
    ticks.tick(("keys", ask(halt=True)))
    ticks.tick(("voice", ask(halt=True)))
    ticks.tick(("voice", ask(resume=True)))  # refused: withdraws voice's own stop
    ticks.decisions()
    ticks.tick(("voice", ask(halt=True)))
    assert ticks.reasons() == [("voice", "stop", Outcome.ACCEPTED, "already halted")]
    assert not ticks.tick(("keys", ask(resume=True))).resume, "voice's stop holds again"


def test_two_stops_of_one_rank_are_lifted_one_by_one_each_by_its_own_source():
    ticks = Ticks()
    ticks.tick(("voice", ask(halt=True)), ("keys", ask(halt=True)))
    ticks.decisions()
    assert not ticks.tick(("voice", ask(resume=True))).resume, "the keys' stop still holds"
    assert ticks.reasons() == [
        ("voice", "resume", Outcome.REFUSED, "held by keys (user); its own stop withdrawn")
    ], "the log should say the refused resume withdrew its own stop"
    assert ticks.tick(("keys", ask(resume=True))).resume, (
        "neither stop should hold the other forever"
    )


def test_one_resume_lifts_every_stop_it_outranks():
    ticks = Ticks()
    ticks.tick(("explore", ask(halt=True)))
    ticks.tick(("keys", ask(halt=True)))
    assert ticks.tick(("reflex", ask(resume=True))).resume, "the reflex outranks both"


def test_a_resume_when_not_halted_is_ignored():
    ticks = Ticks()
    outputs = ticks.tick(("keys", ask(resume=True)))
    assert not outputs.resume and not outputs.halt
    assert ticks.reasons() == [("keys", "resume", Outcome.IGNORED, "not halted")]


# --- Halts the arbiter did not order ----------------------------------------------------------------


def test_a_halt_from_outside_ends_the_holders_drive_and_holds_as_the_drives():
    ticks = Ticks()
    ticks.tick(("keys", ask(SLOW)))
    ticks.decisions()
    outputs = ticks.tick(("keys", ask(SLOW)), halted=True)  # a direct drive.halt() in between
    assert outputs.command is None and not outputs.halt and not outputs.resume
    assert ticks.decisions()[:2] == [
        (DRIVE, "stop", Outcome.ACCEPTED),
        ("keys", "drive", Outcome.ENDED),
    ]
    assert not ticks.tick(("explore", ask(resume=True))).resume, "the drive's ranks as autonomy"
    assert ticks.tick(("keys", ask(resume=True))).resume, "a user lifts it"


def test_a_run_that_starts_halted_holds_as_the_drives():
    ticks = Ticks()
    assert ticks.tick(("explore", ask(FAST)), halted=True).command is None
    assert ticks.decisions()[0] == (DRIVE, "stop", Outcome.ACCEPTED)
    assert ticks.tick(("keys", ask(resume=True))).resume


def test_a_resume_from_outside_while_a_stop_holds_halts_again():
    ticks = Ticks()
    ticks.tick(("voice", ask(halt=True)))
    ticks.decisions()
    outputs = ticks.tick(("explore", ask(FAST)), halted=False)  # resumed behind the arbiter's back
    assert outputs.halt and outputs.command is None, "voice's stop is still in force"
    assert ticks.decisions()[0] == (DRIVE, "stop", Outcome.ACCEPTED)


@pytest.mark.parametrize("stopper", ["explore", "voice"])
def test_a_halt_first_seen_on_a_stops_tick_is_that_stops(stopper):
    """A source that halts the drive directly posts its stop first (voice), so the latch it set is
    first seen on its stop's tick: the halt is that stop's, not one nobody ordered."""
    ticks = Ticks()
    ticks.tick(("explore", ask(FAST)))
    ticks.decisions()
    ticks.tick((stopper, ask(halt=True)), halted=True)  # the latch was clear last tick
    assert ticks.reasons() == [
        (stopper, "stop", Outcome.ACCEPTED, "halted"),
        ("explore", "drive", Outcome.ENDED, f"stopped by {stopper}"),
    ], "no halt nobody ordered, and the stop is the one that halted"
    assert ticks.tick((stopper, ask(resume=True))).resume, "its own source lifts it alone"


def test_a_halt_seen_before_a_stops_tick_is_still_the_drives():
    ticks = Ticks()
    ticks.tick(("explore", ask(FAST)))
    ticks.decisions()
    ticks.tick(halted=True)  # halted from outside, with no stop on its tick
    ticks.tick(("voice", ask(halt=True)))
    assert ticks.reasons() == [
        (DRIVE, "stop", Outcome.ACCEPTED, "halted outside the arbiter"),
        ("explore", "drive", Outcome.ENDED, "the drive was halted"),
        ("voice", "stop", Outcome.ACCEPTED, "already halted"),
    ]


def test_a_run_that_starts_halted_with_an_autonomy_stop_holds_as_the_drives():
    ticks = Ticks()
    ticks.tick(("explore", ask(halt=True)), halted=True)
    ticks.decisions()
    assert not ticks.tick(("explore", ask(resume=True))).resume
    assert ticks.reasons() == [
        ("explore", "resume", Outcome.REFUSED, "held by drive (autonomy); its own stop withdrawn")
    ]


def test_a_refused_resume_lifts_no_other_sources_stop():
    ticks = Ticks({**SOURCES, "planner": Priority.AUTONOMY})
    ticks.tick(("explore", ask(halt=True)))
    ticks.tick(("voice", ask(halt=True)))
    ticks.decisions()
    assert not ticks.tick(("keys", ask(resume=True))).resume, "voice's stop stands"
    assert ticks.reasons() == [("keys", "resume", Outcome.REFUSED, "held by voice (user)")], (
        "it names only what it may not lift"
    )
    ticks.tick(("planner", ask(resume=True)))
    assert ticks.reasons() == [
        ("planner", "resume", Outcome.REFUSED, "held by explore (autonomy), voice (user)")
    ], "the keys' refused resume left the explorer's stop in force"


def test_a_second_resume_on_the_tick_of_the_first_is_recorded_as_such():
    ticks = Ticks()
    ticks.tick(("keys", ask(halt=True)))
    ticks.decisions()
    outputs = ticks.tick(("keys", ask(resume=True)), ("reflex", ask(resume=True)))
    assert outputs.resume
    assert ticks.reasons() == [
        ("keys", "resume", Outcome.ACCEPTED, "resumed"),
        ("reflex", "resume", Outcome.IGNORED, "already resumed by keys on this tick"),
    ]


# --- Priorities between drives ----------------------------------------------------------------------


def test_a_lower_priority_drive_is_refused_with_its_reason_once_per_run():
    ticks = Ticks()
    ticks.tick(("keys", ask(SLOW)))
    ticks.decisions()
    for _ in range(3):
        assert ticks.tick(("explore", ask(FAST)), ("keys", ask(SLOW))).command == SLOW
    assert ticks.reasons() == [
        ("explore", "drive", Outcome.REFUSED, "keys (user) holds the drive")
    ], "recorded once for the run of refusals"
    assert ticks.tick(("explore", ask(FAST)), ("keys", ask())).command == FAST, "falls back at once"
    assert ticks.decisions() == [
        ("keys", "drive", Outcome.ENDED),
        ("explore", "drive", Outcome.ACCEPTED),
    ]
    ticks.tick(("explore", ask(FAST)), ("keys", ask(SLOW)))
    assert ("explore", "drive", Outcome.REFUSED) in ticks.decisions(), "a new run, recorded again"


def test_a_higher_priority_drive_takes_the_drive_from_a_lower_one():
    ticks = Ticks()
    ticks.tick(("explore", ask(FAST)))
    ticks.decisions()
    assert ticks.tick(("explore", ask(FAST)), ("keys", ask(SLOW))).command == SLOW
    assert ticks.reasons() == [
        ("explore", "drive", Outcome.ENDED, "taken by keys"),
        ("keys", "drive", Outcome.ACCEPTED, "took the drive from explore"),
        ("explore", "drive", Outcome.REFUSED, "keys (user) holds the drive"),
    ]


@pytest.mark.parametrize("keys_first", [True, False], ids=["keys first", "explore first"])
def test_of_two_priorities_in_one_tick_the_higher_wins_in_either_order(keys_first):
    ticks = Ticks()
    requests = [("keys", ask(SLOW)), ("explore", ask(FAST))]
    assert ticks.tick(*(requests if keys_first else reversed(requests))).command == SLOW


def test_equal_priorities_trade_the_drive_only_when_one_starts_or_changes():
    ticks = Ticks()
    assert ticks.tick(("keys", ask(SLOW)), ("voice", ask(FAST))).command == FAST, (
        "both start in one tick: the later registered wins"
    )
    ticks.decisions()
    for _ in range(3):
        assert ticks.tick(("keys", ask(SLOW)), ("voice", ask(FAST))).command == FAST
    assert ticks.decisions() == [], "two steady sources do not trade the drive"
    assert ticks.tick(("keys", ask(TURN)), ("voice", ask(FAST))).command == TURN, "keys changed"
    assert ticks.tick(("keys", ask(TURN)), ("voice", ask(FAST))).command == TURN, "and keep it"
    assert ticks.tick(("keys", ask(TURN)), ("voice", ask(SLOW))).command == SLOW, "voice changed"
    ticks.tick(("voice", ask(SLOW)))
    assert ticks.tick(("keys", ask(TURN)), ("voice", ask(SLOW))).command == TURN, (
        "keys started sending again"
    )


# --- Forfeit: the drive lost to a peer's new command -----------------------------------------------


def _keys_take_it_from_voice(ticks):
    """Voice drives a lease; the keys start (an edge) and take the drive; voice keeps asking."""
    ticks.tick(("explore", ask(TURN)), ("voice", ask(FAST)))
    ticks.tick(("explore", ask(TURN)), ("keys", ask(SLOW)), ("voice", ask(FAST)))
    ticks.decisions()


def test_a_source_that_lost_the_drive_to_a_peers_edge_does_not_get_it_back_unasked():
    ticks = Ticks()
    ticks.tick(("explore", ask(TURN)), ("voice", ask(FAST)))
    ticks.decisions()
    ticks.tick(("explore", ask(TURN)), ("keys", ask(SLOW)), ("voice", ask(FAST)))
    assert ticks.reasons() == [
        ("voice", "drive", Outcome.ENDED, "taken by keys"),
        ("keys", "drive", Outcome.ACCEPTED, "took the drive from voice"),
        ("explore", "drive", Outcome.REFUSED, "keys (user) holds the drive"),
        ("voice", "drive", Outcome.REFUSED, "forfeited to keys: a new command takes it back"),
    ]
    outputs = ticks.tick(("explore", ask(TURN)), ("voice", ask(FAST)))  # the keys let go
    assert outputs.command == TURN, "voice's old lease does not drive again: the explorer does"
    assert ticks.reasons() == [
        ("keys", "drive", Outcome.ENDED, "stopped sending"),
        ("explore", "drive", Outcome.ACCEPTED, "took the drive"),
    ], "voice's refusal is recorded once for its run"
    assert ticks.tick(("voice", ask(FAST))).command == IDLE, "alone, it still is not driven"
    assert ticks.reasons() == [("explore", "drive", Outcome.ENDED, "stopped sending")], (
        "alone, voice's refusal is still the same run: not recorded again"
    )
    assert ticks.tick(("explore", ask(TURN)), ("voice", ask(FAST))).command == TURN
    assert ticks.reasons() == [("explore", "drive", Outcome.ACCEPTED, "took the drive")], (
        "the explorer takes the drive again; voice's refusal is still the same run"
    )


def test_a_new_command_takes_a_forfeited_drive_back():
    ticks = Ticks()
    _keys_take_it_from_voice(ticks)
    ticks.tick(("voice", ask(FAST)))
    assert ticks.tick(("voice", ask(TURN))).command == TURN, "a new command is an edge"
    assert ticks.tick(("voice", ask(TURN))).command == TURN, "and it holds the drive again"


def test_falling_silent_ends_a_forfeit():
    ticks = Ticks()
    _keys_take_it_from_voice(ticks)
    ticks.tick(("keys", ask(SLOW)))  # voice silent for a tick
    ticks.tick()
    assert ticks.tick(("voice", ask(FAST))).command == FAST, "starting again is an edge"


def _pre_empted(ticks):
    ticks.tick(("voice", ask(FAST)), ("reflex", ask(TURN)))


def _stopped(ticks):
    ticks.tick(("voice", ask(FAST)), ("keys", ask(halt=True)))
    ticks.tick(("voice", ask(FAST)))  # still asking, through the stop


@pytest.mark.parametrize(
    "lose", [_pre_empted, _stopped], ids=["pre-empted by a higher rank", "stopped"]
)
def test_losing_the_drive_to_a_higher_rank_or_a_stop_is_no_forfeit(lose):
    ticks = Ticks()
    ticks.tick(("voice", ask(FAST)))
    lose(ticks)
    assert ticks.tick(("keys", ask(resume=True)), ("voice", ask(FAST))).command == FAST, (
        "voice asked the same throughout and nobody of its rank took the drive"
    )


def test_of_three_peers_each_that_lost_the_drive_to_an_edge_waits_for_a_new_command():
    ticks = Ticks({"a": Priority.USER, "b": Priority.USER, "c": Priority.USER})
    ticks.tick(("a", ask(SLOW)))
    ticks.tick(("a", ask(SLOW)), ("b", ask(FAST)))  # b takes it from a: a forfeits
    ticks.tick(("a", ask(SLOW)), ("b", ask(FAST)), ("c", ask(TURN)))  # c takes it from b
    assert ticks.tick(("a", ask(SLOW)), ("b", ask(FAST))).command == IDLE, (
        "c let go: a and b both lost the drive to an edge, so neither takes it unasked"
    )
    assert ticks.tick(("a", ask(TURN)), ("b", ask(FAST))).command == TURN, "a new command does"


def test_a_bystander_that_never_held_the_drive_does_not_forfeit_it():
    ticks = Ticks({"a": Priority.USER, "b": Priority.USER, "c": Priority.USER})
    ticks.tick(("a", ask(SLOW)), ("b", ask(FAST)))  # both start: b, the later, takes it
    ticks.tick(("a", ask(SLOW)), ("b", ask(FAST)), ("c", ask(TURN)))  # c takes it from b
    assert ticks.tick(("a", ask(SLOW)), ("b", ask(FAST))).command == SLOW, (
        "c let go: b lost the drive to c's edge, but a never held it, so a takes it"
    )
    assert ("b", "drive", Outcome.REFUSED, "forfeited to c: a new command takes it back") in (
        ticks.reasons()
    )


def test_a_non_holder_that_changes_takes_the_drive_even_when_the_holder_changes_too():
    ticks = Ticks()
    ticks.tick(("voice", ask(FAST)))
    assert ticks.tick(("keys", ask(TURN)), ("voice", ask(SLOW))).command == TURN, (
        "voice held the drive: keys, not holding it, changed"
    )


def test_a_holder_that_changed_its_command_on_the_tick_it_lost_the_drive_does_not_forfeit():
    ticks = Ticks()
    ticks.tick(("voice", ask(FAST)))
    ticks.tick(("keys", ask(TURN)), ("voice", ask(SLOW)))  # keys take it; voice changed too
    ticks.decisions()
    assert ticks.tick(("voice", ask(SLOW))).command == SLOW, (
        "voice's new command was an edge of its own: it takes the drive once the keys let go"
    )
    assert ticks.reasons() == [
        ("keys", "drive", Outcome.ENDED, "stopped sending"),
        ("voice", "drive", Outcome.ACCEPTED, "took the drive"),
    ]


def test_after_a_resume_those_that_asked_the_same_through_the_stop_have_no_edge():
    ticks = Ticks()
    ticks.tick(("voice", ask(FAST)))  # voice holds; keys silent
    ticks.tick(("keys", ask(SLOW)), ("voice", ask(FAST)), ("reflex", ask(halt=True)))
    ticks.tick(("keys", ask(SLOW)), ("voice", ask(FAST)))
    outputs = ticks.tick(("keys", ask(SLOW)), ("voice", ask(FAST)), ("reflex", ask(resume=True)))
    assert outputs.resume and outputs.command == FAST, (
        "nobody holds after the stop and neither changed since the last tick: the later wins"
    )


def test_while_halted_nothing_is_commanded_and_drives_are_refused():
    ticks = Ticks()
    ticks.tick(("keys", ask(halt=True)))
    ticks.decisions()
    for _ in range(2):
        outputs = ticks.tick(("explore", ask(FAST)), ("reflex", ask(TURN)))
        assert outputs.command is None and not outputs.halt
    assert ticks.reasons() == [
        ("explore", "drive", Outcome.REFUSED, "halted"),
        ("reflex", "drive", Outcome.REFUSED, "halted"),
    ]


@pytest.mark.parametrize("own_stop", [True, False], ids=["own stop", "explorer's stop"])
def test_a_resume_and_a_command_in_one_tick_drive(own_stop):
    ticks = Ticks()
    ticks.tick(("keys" if own_stop else "explore", ask(halt=True)))
    outputs = ticks.tick(("explore", ask(FAST)), ("keys", ask(SLOW, resume=True)))
    assert outputs.resume and outputs.command == SLOW


def test_a_resume_in_one_tick_lets_a_source_stepped_before_it_drive():
    ticks = Ticks()
    ticks.tick(("keys", ask(halt=True)))
    outputs = ticks.tick(("explore", ask(FAST)), ("keys", ask(resume=True)))
    assert outputs.resume and outputs.command == FAST, "resumes come before drives"


# --- Setting it up ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("sources", "message"),
    [
        ({}, "at least one source"),
        ({DRIVE: Priority.USER}, "reserved"),
        ({"keys": 1}, "Priority"),
        ({"": Priority.USER}, "name"),
    ],
)
def test_a_bad_set_of_sources_is_refused(sources, message):
    with pytest.raises(ValueError, match=message):
        Arbiter(sources)


def test_a_request_from_a_source_not_registered_is_refused():
    with pytest.raises(ValueError, match="'ros' is not a source"):
        Arbiter(SOURCES).tick(0, [("ros", ask(FAST))], False)


def test_decisions_are_handed_over_once_with_their_time():
    ticks = Ticks()
    ticks.tick()
    ticks.tick(("keys", ask(SLOW)))
    decisions = ticks.arbiter.decisions()
    assert [d.time_ns for d in decisions] == [100_000_000]
    assert ticks.arbiter.decisions() == (), "drained"


# --- The step around the sources --------------------------------------------------------------------


class Recording:
    """A step that asks for ``outputs`` every tick and keeps what it was given."""

    def __init__(self, outputs):
        self.outputs = outputs
        self.seen = []

    def step(self, now_ns, sensors):
        self.seen.append((now_ns, sensors))
        return self.outputs


def test_a_sources_sound_passes_the_arbiter_the_later_sources_winning():
    first, second = Clip(bytes(2), DEFAULT_FORMAT), Clip(bytes(4), DEFAULT_FORMAT)
    sources = {
        "explore": (Priority.AUTONOMY, Recording(Outputs(sound=first))),
        "keys": (Priority.USER, Recording(Outputs(sound=second))),
        "quiet": (Priority.USER, Recording(Outputs())),
    }
    assert ArbiterStep(sources).step(0, Sensors()).sound == second
    alone = {"explore": sources["explore"], "quiet": sources["quiet"]}
    assert ArbiterStep(alone).step(0, Sensors()).sound == first
    assert ArbiterStep({"quiet": sources["quiet"]}).step(0, Sensors()).sound is None


def test_the_step_asks_each_source_with_the_ticks_sensors_and_merges_their_lights():
    explore = Recording(Outputs(command=FAST, lights={"status": True, "head": False}))
    keys = Recording(Outputs(command=SLOW, lights={"status": False}, actuators={"arm": 1}))
    step = ArbiterStep({"explore": (Priority.AUTONOMY, explore), "keys": (Priority.USER, keys)})
    sensors = Sensors(events=(265, "an event"), drive_halted=False)
    outputs = step.step(7, sensors)
    assert explore.seen == keys.seen == [(7, sensors)], "every source sees the tick as it came"
    assert outputs == Outputs(
        command=SLOW, lights={"status": False, "head": False}, actuators={"arm": 1}
    ), "the arbiter's command; lights and actuators merged, the later source's winning"
    assert [d.source for d in step.arbiter.decisions()] == ["keys", "explore"]


def test_the_step_reads_the_drives_latch_from_the_sensors():
    keys = Recording(Outputs(command=SLOW))
    step = ArbiterStep({"keys": (Priority.USER, keys)})
    assert step.step(0, Sensors(drive_halted=True)).command is None
    assert step.arbiter.decisions()[0].source == DRIVE


def test_a_decision_reads_as_one_line_with_its_time_in_seconds():
    decision = Decision(1_500_000_000, "keys", "drive", Outcome.ACCEPTED, "took the drive")
    assert decision_line(decision) == "   1.50 s  keys drive accepted: took the drive"
