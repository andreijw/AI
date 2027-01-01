"""``python -m rl_hardware.virtual --explore|--map ... --voice FILE``: tasks by voice, the Behaviour
layer's PR 6. "robot go to <place>", "robot go home" and "robot explore" replace the running task
(the maintainer's decision, 2026-12-24), the rest of the list following; a task the list refuses is
recorded with its reason; ``--place NAME=X,Y[,THETA]`` names a place that ``--go-to NAME`` and voice
can use in an ``--explore`` run.

The wiring and the flags run without MuJoCo; the runs need it (CI's Virtual Robot job)."""

import re

import pytest

from rl_hardware.runtime.executive import (
    Refused,
    Replace,
    TaskEnd,
    TaskReport,
    TaskResult,
)
from rl_hardware.virtual import cli
from rl_hardware.virtual.voice import voice_tasks
from rl_hardware.voice.events import Heard
from rl_hardware.voice.intents import HOME, Direction, Explore, GoTo, Move
from rl_hardware.voice.speech import Transcript
from tests.helpers import needs_mujoco
from tests.virtual_helpers import nothing_may_run

SEED = 1  # VR-5's room: exploring completes in 544 steps, its task ending at 54.3 s
MAP_SEED = 10008  # tests/test_virtual_places.py's two-session room
DESK = "4.3,3.95"  # beside seed 1's start (3.81, 3.95), mapped within the first seconds
REACHED = re.compile(
    r"went to {name}: reached at [\d.]+ s \(\d+ steps\); ([\d.]+) m from the place"
)


def heard(intent, text="robot something"):
    return Heard(0, Transcript(text, 0.9, True, 0), intent)


# --- Voice's tasks, wired without MuJoCo ----------------------------------------------------------


def test_a_heard_task_is_handed_to_its_builder_and_anything_else_is_not_the_list_s():
    asked = []

    def go_to(name):
        asked.append(name)
        return Replace(f"leg to {name}")

    def explore(remaining):
        asked.append(("explore", remaining))
        return Refused("exploring again", "an exploration is running or waiting")

    tasks = voice_tasks(go_to, explore)
    assert tasks(heard(GoTo("dock")), ()) == Replace("leg to dock")
    assert tasks(heard(GoTo(HOME)), ()) == Replace("leg to start"), "home is the start pose"
    waiting = ("room",)
    assert tasks(heard(Explore()), waiting) == Refused(
        "exploring again", "an exploration is running or waiting"
    )
    assert asked == ["dock", "start", ("explore", waiting)]
    assert tasks(heard(Move(Direction.FORWARD)), ()) is None, "voice's own: a lease"
    assert tasks(heard(None), ()) is None, "no command, or heard while the listener fails"
    assert tasks("a key", ()) is None


def report(name, end, started=0):
    return TaskReport(1, 1, name, TaskResult(end, "why"), started, 1)


@pytest.mark.parametrize(
    ("ends", "status"),
    [
        ([TaskEnd.SUCCEEDED], 0),
        ([TaskEnd.REPLACED, TaskEnd.SUCCEEDED], 0),
        ([TaskEnd.SUCCEEDED, TaskEnd.REPLACED], 0),
        ([TaskEnd.REPLACED], 0),
        ([TaskEnd.FAILED, TaskEnd.SUCCEEDED], cli.TASK_FAILED_EXIT),
        ([TaskEnd.TIMED_OUT], cli.TASK_FAILED_EXIT),
        ([TaskEnd.SUCCEEDED, TaskEnd.UNFINISHED], cli.TASK_FAILED_EXIT),
        ([TaskEnd.FAILED, TaskEnd.SKIPPED], cli.TASK_FAILED_EXIT),
    ],
)
def test_a_route_exits_0_when_every_go_to_not_replaced_reached_its_place(ends, status):
    assert cli.route_status([report("dock", end) for end in ends]) == status


# --- Refused before the robot starts ---------------------------------------------------------------


def refused(argv, capsys):
    with pytest.raises(SystemExit) as exit_info:
        cli.main(argv)
    assert exit_info.value.code == 2
    return capsys.readouterr().err


@pytest.mark.parametrize(
    ("more", "complaint"),
    [
        (["--go-to", "desk"], "--go-to desk: a leg is"),
        (["--place", "desk=here", "--go-to", "desk"], "--place desk=here needs --save-map"),
        (
            ["--save-map", "{map}", "--place", "desk=here", "--go-to", "desk"],
            "--go-to desk: place 'desk' is where SLAM is when the map is saved",
        ),
        (["--place", "stop sign=1,1", "--voice", "{voice}"], "stop word"),
        (["--place", "home=1,1", "--voice", "{voice}"], "sounds like 'go home'"),
        (["--place", "desk 2=1,1", "--voice", "{voice}"], "letters"),
        (["--place", "desk=1,1", "--place", "Desk=2,2", "--voice", "{voice}"], "same"),
    ],
    ids=[
        "go-to an unnamed place",
        "here without save-map",
        "go-to a here place",
        "a stop word",
        "home",
        "a digit",
        "two names alike",
    ],
)
def test_a_place_voice_or_a_leg_cannot_take_is_refused_before_anything_runs(
    more, complaint, tmp_path, monkeypatch, capsys
):
    nothing_may_run(monkeypatch)
    voice = tmp_path / "v.voice"
    voice.write_text("1 robot go home\n", encoding="utf-8")
    filled = [part.format(map=tmp_path / "m.npz", voice=voice) for part in more]
    argv = ["--explore", "--headless", "--seconds", "60", *filled]
    assert complaint in refused(argv, capsys)


def test_without_voice_a_place_name_voice_could_not_take_is_still_a_place(monkeypatch):
    """The name rules are voice's: a map can still be saved with ``desk 2``, so the run starts."""
    nothing_may_run(monkeypatch)
    argv = ["--explore", "--headless", "--seconds", "60", "--place", "desk 2=1,1"]
    with pytest.raises(AssertionError, match="a run started"):
        cli.main(argv)


# --- Runs -----------------------------------------------------------------------------------------


def voiced(tmp_path, capsys, script, *argv):
    path = tmp_path / "tasks.voice"
    path.write_text(script, encoding="utf-8")
    status = cli.main([*argv, "--headless", "--seconds", "120", "--voice", str(path)])
    return status, capsys.readouterr().out


def task_end(out, index, count, name, end):
    found = re.search(
        rf"^ *([\d.]+) s  \w+ task {index} of {count} \({re.escape(name)}\) {end}",
        out,
        flags=re.MULTILINE,
    )
    assert found, f"no task {index} of {count} ({name}) {end}:\n{out}"
    return float(found.group(1))


@needs_mujoco
def test_go_home_while_exploring_replaces_the_exploration_and_the_route_follows(tmp_path, capsys):
    """The exploration is replaced by the leg home, then ``--go-to desk`` runs; an explore heard
    while exploring is refused with its line, and a place no one named is no command at all (the
    grammar holds only the places given)."""
    script = "10 robot explore\n11 robot go to garage\n12 robot go home\n"
    argv = ["--explore", "--seed", str(SEED), "--place", f"desk={DESK}", "--go-to", "desk"]
    status, out = voiced(tmp_path, capsys, script, *argv)
    assert status == 0, out
    assert re.search(
        r"explore refused exploring again: an exploration is running or waiting", out
    ), out
    assert re.search(r'ignore +no command  \("robot go to garage"', out), out
    replaced = task_end(out, 1, 2, "room", "replaced: replaced by start")
    assert 12.0 <= replaced < 12.3, out
    task_end(out, 2, 3, "start", "succeeded")
    task_end(out, 3, 3, "desk", "succeeded")
    assert f"exploration replaced at {replaced:.1f} s" in out, out
    found = REACHED.pattern.format(name="desk")
    assert re.search(found, out), out
    assert "task" in out and "handed to the task list" in out, "voice's own line for each"


@needs_mujoco
def test_a_go_to_heard_after_exploring_goes_there_and_holds_the_run_open_for_it(tmp_path, capsys):
    """Exploring ends at 54.3 s; the run waits for the phrase at 60 s, then for its leg."""
    script = "60 robot go to desk\n"
    argv = ["--explore", "--seed", str(SEED), "--place", f"desk={DESK}"]
    status, out = voiced(tmp_path, capsys, script, *argv)
    assert status == 0, out
    task_end(out, 1, 1, "room", r"succeeded: complete \(544 steps\)")
    started = task_end(out, 2, 2, "desk", "succeeded")
    assert started > 60.0, out
    distance = re.search(REACHED.pattern.format(name="desk"), out)
    assert distance and float(distance.group(1)) < 0.3, out
    assert "exploration complete at 54.3 s" in out, "the exploration's own end"


@needs_mujoco
def test_the_closing_distance_is_where_the_go_to_ended_not_where_a_later_task_left_the_robot(
    tmp_path, capsys
):
    """An exploration asked for after the desk was reached drives on; the desk's line is still
    measured where its leg ended."""
    script = "12 robot go to desk\n25 robot explore\n"
    argv = ["--explore", "--seed", str(SEED), "--place", f"desk={DESK}"]
    status, out = voiced(tmp_path, capsys, script, *argv)
    assert status == 0, out
    task_end(out, 3, 3, "room", "succeeded")
    distance = re.search(REACHED.pattern.format(name="desk"), out)
    assert distance and float(distance.group(1)) < 0.3, out


@pytest.fixture(scope="module")
def saved_map(tmp_path_factory):
    """Room 10008 explored, its map saved with ``dock`` where the exploration ended and ``desk 2``,
    a name voice cannot take."""
    path = tmp_path_factory.mktemp("voice_tasks") / "m.npz"
    argv = ["--explore", "--headless", "--seed", str(MAP_SEED), "--save-map", str(path)]
    assert cli.main([*argv, "--place", "dock=here", "--place", "desk 2=3,3"]) == 0
    return path


@needs_mujoco
def test_on_a_saved_map_go_home_replaces_the_leg_and_explore_is_refused(
    saved_map, tmp_path, capsys
):
    """The map's ``desk 2`` is left out of voice with a note (a saved map's names cannot change), so
    "robot go to desk two" is no command; the run waits for the key script's last key at 30 s."""
    keys = tmp_path / "late.keys"
    keys.write_text("30 blink\n", encoding="utf-8")
    # The leg to the dock takes 4.8 s (49 steps) on room 10008's map: home is asked for before.
    script = "2 robot go to desk two\n3 robot go home\n4 robot explore\n"
    argv = [
        "--map",
        str(saved_map),
        "--go-to",
        "dock",
        "--seed",
        str(MAP_SEED),
        "--keys",
        str(keys),
    ]
    status, out = voiced(tmp_path, capsys, script, *argv)
    assert status == 0, out
    assert (
        "note: voice cannot go to the map's place 'desk 2': place 'desk 2' must be said in" in out
    )
    assert re.search(r'ignore +no command  \("robot go to desk two"', out), out
    sonar = re.findall(r"^ *([\d.]+) s  front", out, flags=re.MULTILINE)
    assert 29.5 <= float(sonar[-1]) < 31.0, "held open to the last key, then ended with the route"
    task_end(out, 1, 1, "dock", "replaced: replaced by start")
    task_end(out, 2, 2, "start", "succeeded")
    assert "go_to refused exploring again: no SLAM session: explore needs --explore" in out, out
    distance = re.search(REACHED.pattern.format(name="start"), out)
    assert distance and float(distance.group(1)) < 0.3, out
