"""``python -m rl_hardware.virtual --map FILE.npz --go-to NAME``: a second session goes to a place
saved with the map of the first (``--explore --save-map FILE.npz --place NAME=...``), localizing on
that map with its own noise (:mod:`rl_hardware.virtual.localize`).

The two-session check runs on room 10008, with room 10009 as the wrong room and a 1 m start error
in 10008. A place 5 cm from the room's edge is too close to it however the exploration ends, so it
stands for every place the save refuses (CHANGELOG.md, 2026-12-23): a "here" with no path (room
10020 on Windows) is not tested here, since where a long exploration ends differs between machines
(on Linux room 10020's ends where the start reaches it); ``tests/test_runtime_explore.py`` tests
the save's refusal of a place with no path."""

import dataclasses
import math
import os
import re
import stat
from types import SimpleNamespace

import numpy as np
import pytest

from rl_hardware.runtime.executive import TaskEnd, TaskReport, TaskResult
from rl_hardware.runtime.explore import SlamSession
from rl_hardware.virtual import cli
from rl_hardware.virtual import explore as explore_module
from rl_hardware.virtual import localize as localize_module
from rl_hardware.virtual.explore import exploring_params
from rl_hardware.virtual.localize import going_params, localize_stream, outcome
from rl_navigation.mapping.grid import LIDAR_LOG_ODDS
from rl_navigation.mapping.saved_map import SavedMap
from tests.helpers import needs_mujoco, needs_video
from tests.virtual_helpers import hardware, nothing_may_run

MS = 1_000_000
SEED, WRONG_ROOM = 10008, 10009
# Metres from the place, true pose: the dev team's bound over the largest the PR 2b probe measured,
# 0.243 m over 142 goals reached in rooms 10000 to 10047 (the plan's 0.224 m was an earlier run's).
REACHED_BOUND = 0.30
SETTLED_ERROR, START_MOTION = 0.1, 0.05  # the maintainer's start-error rule (2026-12-23)
REACHED_LINE = re.compile(
    r"went to dock: reached at [\d.]+ s \(\d+ steps\); ([\d.]+) m from the place \(true pose\)"
)


def small_map(path, places=None, seed=SEED, size=2):
    """A ``size`` x ``size`` m map, every cell observed and free, with ``places``, saved to
    ``path``."""
    cells = 2 * size
    SavedMap(
        np.full((cells, cells), -1.5),
        np.ones((cells, cells), dtype=bool),
        0.5,
        (0.0, 0.0),
        LIDAR_LOG_ODDS,
        (0.0, 0.0, float(size), float(size)),
        places=places or {"dock": (1.0, 1.0, 0.0)},
        meta={"seed": seed},
    ).save(path)
    return path


def refused(argv, capsys):
    with pytest.raises(SystemExit) as exit_info:
        cli.main(argv)
    assert exit_info.value.code == 2
    return capsys.readouterr().err


# --- Refused before the robot starts ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("argv", "complaint"),
    [
        (["--go-to", "dock"], "--go-to needs --map"),
        (["--go-to", "dock", "--go-to", "desk"], "--go-to needs --map"),
        (["--map", "{map}"], "--map needs --go-to"),
        (["--map", "{map}", "--go-to", "dock", "--explore"], "not allowed with argument --explore"),
        (["--map", "{map}", "--go-to", "dock", "--demo"], "not allowed with argument --demo"),
        (["--start-error", "1,0,0"], "--start-error needs --map"),
        (["--headless", "--seconds", "1", "--place", "dock=here"], "--place needs --explore"),
        (["--headless", "--explore", "--place", "dock=here"], "--place dock=here needs --save-map"),
        (["--map", "{map}", "--go-to", "dock", "--place", "desk=1,1"], "--place needs --explore"),
        (["--map", "{map}", "--go-to", "dock", "--start-error", "1,0"], "three numbers"),
        (["--map", "{map}", "--go-to", "dock", "--start-error", "a,0,0"], "three numbers"),
        (["--map", "{map}", "--go-to", "dock", "--start-error", "inf,0,0"], "must be finite"),
        (
            ["--map", "{map}", "--go-to", "dock", "--headless", "--keys", "{keys}"],
            "--headless --map --keys needs --seconds",
        ),
        (["--check-model", "--map", "{map}"], "drop --map"),
    ],
    ids=[
        "go-to without map",
        "route without map",
        "map without go-to",
        "with explore",
        "with demo",
        "start error without map",
        "place without explore",
        "here without save-map",
        "place with map",
        "start error of two numbers",
        "start error not a number",
        "start error not finite",
        "headless keys without seconds",
        "check-model",
    ],
)
def test_a_go_to_or_place_flag_out_of_place_is_refused_before_anything_runs(
    argv, complaint, tmp_path, monkeypatch, capsys
):
    nothing_may_run(monkeypatch)
    keys = tmp_path / "drive.keys"
    keys.write_text("0.5 forward\n", encoding="utf-8")
    path = small_map(tmp_path / "m.npz")
    filled = [part.format(map=path, keys=keys) for part in argv]
    assert re.search(re.escape(complaint), refused(filled, capsys))


@pytest.mark.parametrize(
    ("place", "complaint"),
    [
        ("dock", "NAME=here or NAME=X,Y"),
        ("dock=1", "NAME=here or NAME=X,Y"),
        ("dock=a,b", "NAME=here or NAME=X,Y"),
        ("=1,2", "non-empty"),
    ],
)
def test_a_place_that_is_not_well_formed_is_refused_before_anything_runs(
    place, complaint, tmp_path, monkeypatch, capsys
):
    nothing_may_run(monkeypatch)
    path = tmp_path / "m.npz"
    argv = ["--headless", "--explore", "--save-map", str(path), "--place", place]
    err = refused(argv, capsys)
    assert "--place" in err and complaint in err
    assert list(tmp_path.iterdir()) == []


def test_a_name_given_twice_is_refused(tmp_path, monkeypatch, capsys):
    nothing_may_run(monkeypatch)
    argv = ["--headless", "--explore", "--save-map", str(tmp_path / "m.npz")]
    err = refused([*argv, "--place", "dock=here", "--place", "dock=1,1"], capsys)
    assert "--place dock is given twice" in err


@pytest.mark.parametrize(
    ("make", "complaint"),
    [
        (lambda path: path.write_bytes(b"not a map"), "--map {path}: "),
        (lambda path: None, "--map {path}: "),
    ],
    ids=["not a map", "missing"],
)
def test_a_map_that_does_not_load_is_refused_with_why(
    make, complaint, tmp_path, monkeypatch, capsys
):
    nothing_may_run(monkeypatch)
    path = tmp_path / "m.npz"
    make(path)
    err = refused(["--headless", "--map", str(path), "--go-to", "dock"], capsys)
    assert complaint.format(path=path) in err


def test_a_routes_later_name_the_map_does_not_hold_is_refused_before_the_robot_starts(
    tmp_path, monkeypatch, capsys
):
    nothing_may_run(monkeypatch)
    path = small_map(tmp_path / "m.npz", {"dock": (1.0, 1.0, 0.0)})
    argv = ["--headless", "--map", str(path), "--go-to", "dock", "--go-to", "door"]
    assert "--go-to door: the map has no place 'door'; it has 'dock'" in refused(argv, capsys)


def test_a_name_the_map_does_not_hold_is_refused_naming_those_it_does(
    tmp_path, monkeypatch, capsys
):
    nothing_may_run(monkeypatch)
    path = small_map(tmp_path / "m.npz", {"dock": (1.0, 1.0, 0.0), "desk": (0.5, 0.5, 0.0)})
    err = refused(["--headless", "--map", str(path), "--go-to", "door"], capsys)
    assert "--go-to door: the map has no place 'door'; it has 'dock', 'desk'" in err


# --- The localize session ----------------------------------------------------------------------


def test_the_localize_session_draws_its_own_stream_beside_the_rooms_two():
    room_streams = np.random.SeedSequence(SEED).spawn(2)
    stream = localize_stream(SEED)
    assert stream.spawn_key == (2,)
    assert all(stream.spawn_key != child.spawn_key for child in room_streams)
    first = np.random.default_rng(localize_stream(SEED)).random(3)
    np.testing.assert_array_equal(first, np.random.default_rng(stream).random(3))


@needs_mujoco
def test_the_go_to_is_told_the_start_the_footprint_and_the_drive():
    with hardware() as sim:
        params = going_params(sim, (1.0, 2.0, 0.5))
        assert params.start_pose == (1.0, 2.0, 0.5)
        assert params.robot_radius == sim.robot.geometry.footprint_radius
        assert params.drive is sim.robot.params


def leg(status, steps=40):
    """A go-to leg's stand-in to ``dock`` at (1, 1), ended on ``status`` after ``steps`` steps."""
    return SimpleNamespace(name="dock", goal=np.array([1.0, 1.0, 0.0]), status=status, steps=steps)


def ended(end, reason, at_ns=4_000_000_000):
    return TaskReport(1, 1, "dock", TaskResult(end, reason), 0, at_ns)


@pytest.mark.parametrize(
    ("status", "report", "line"),
    [
        (
            "lost",
            ended(TaskEnd.FAILED, "localization lost"),
            "localization lost at 4.0 s: the drive is halted",
        ),
        (
            "no_path",
            ended(TaskEnd.FAILED, "no path"),
            "no path to dock at 4.0 s: the drive is halted",
        ),
        (
            "driving",
            ended(TaskEnd.TIMED_OUT, "not done after 300 s of running time"),
            "went to dock: not done after 300 s of running time, at 4.0 s: the drive is halted",
        ),
        (
            "refused",
            ended(TaskEnd.FAILED, "the map refuses the place (unobserved)"),
            "cannot go to dock: the map refuses the place (unobserved)",
        ),
        (
            "driving",
            ended(TaskEnd.UNFINISHED, "the run ended", 9_000_000_000),
            "went to dock: still driving when the run ended at 9.0 s",
        ),
        (
            "driving",
            ended(TaskEnd.REPLACED, "replaced by start"),
            "went to dock: replaced by start at 4.0 s",
        ),
    ],
)
def test_a_go_to_that_did_not_reach_its_place_says_how_it_ended(status, report, line):
    assert outcome(leg(status), report, (3.0, 3.0, 0.0)) == (line, False)


def test_a_go_to_that_reached_its_place_says_when_and_how_far_from_it_the_robot_stopped():
    report = ended(TaskEnd.SUCCEEDED, "reached (53 steps)", 5_200_000_000)
    line, reached = outcome(leg("reached", steps=53), report, (1.03, 1.04, 2.0))
    assert reached
    assert line == "went to dock: reached at 5.2 s (53 steps); 0.05 m from the place (true pose)"


# --- Two sessions on the virtual robot ------------------------------------------------------------


class Watch:
    """What the go-to did to the true robot: any contact with the room, how far it got from its
    start, and where its estimate was and how far it had moved when it settled."""

    def __init__(self):
        self.contact = False
        self.moved = 0.0
        self.settled = None  # (estimate's error, moved before) at the first settled look


def watching(monkeypatch):
    """Watch every 20 ms of a go-to run, through the run the command line starts."""
    watch = Watch()
    real = cli.run_arbitrated

    def run(sim, seconds, **kwargs):
        robot = sim.robot
        start = robot.true_pose()[:2].copy()
        loop = kwargs["sources"]["go_to"][1].executive.tasks[0].session.loop

        def look():
            truth = robot.true_pose()
            watch.contact |= bool(robot.room_contacts())
            watch.moved = max(watch.moved, math.hypot(*(truth[:2] - start)))
            if watch.settled is None and loop.settled:
                watch.settled = (math.hypot(*(loop.pose[:2] - truth[:2])), watch.moved)

        robot.every(20 * MS, look)
        return real(sim, seconds, **kwargs)

    monkeypatch.setattr(cli, "run_arbitrated", run)
    return watch


@pytest.fixture(scope="session")
def first_session(tmp_path_factory):
    """Room 10008 explored, its map saved with ``dock`` where the exploration ended. Once per
    session (once per pytest-xdist worker that runs one of its tests): conftest runs ``test_a_go_to_can_be_recorded`` (``mujoco_gl``) after every other
    module, where a module-scoped map would be explored again. Read-only, so no test changes what
    the others read; writable again at the end, so the temporary directory can be removed."""
    path = tmp_path_factory.mktemp("places") / "m.npz"
    argv = ["--explore", "--headless", "--seed", str(SEED), "--save-map", str(path)]
    status = cli.main([*argv, "--place", "dock=here"])
    assert status == 0
    os.chmod(path, stat.S_IREAD)
    yield path
    os.chmod(path, stat.S_IREAD | stat.S_IWRITE)


@needs_mujoco
def test_the_first_session_saves_here_as_a_place(first_session):
    saved = SavedMap.load(first_session)
    assert set(saved.places) == {"dock"} and saved.meta["seed"] == SEED


@needs_mujoco
def test_the_second_session_goes_to_the_place_without_touching_anything(
    first_session, monkeypatch, capsys
):
    watch = watching(monkeypatch)
    argv = ["--map", str(first_session), "--go-to", "dock", "--headless", "--seed", str(SEED)]
    assert cli.main(argv) == 0
    out = capsys.readouterr().out
    found = REACHED_LINE.search(out)
    assert found, out
    assert float(found.group(1)) <= REACHED_BOUND
    assert not watch.contact
    assert "note:" not in out, "the map's own room"


@needs_mujoco
def test_a_silent_voice_script_changes_nothing_in_a_go_to(first_session, tmp_path, capsys):
    # --headless --go-to with --voice needs --seconds: a voice script can leave voice's stop holding.
    argv = ["--map", str(first_session), "--go-to", "dock", "--headless", "--seed", str(SEED)]
    argv += ["--seconds", "120"]
    assert cli.main(argv) == 0
    without = capsys.readouterr().out
    silent = tmp_path / "silent.voice"
    silent.write_text("# nothing said\n", encoding="utf-8")
    assert cli.main([*argv, "--voice", str(silent)]) == 0
    assert capsys.readouterr().out == without
    assert REACHED_LINE.search(without), without


@needs_mujoco
def test_in_another_room_the_go_to_is_lost_without_moving(first_session, monkeypatch, capsys):
    watch = watching(monkeypatch)
    argv = ["--map", str(first_session), "--go-to", "dock", "--headless", "--seed", str(WRONG_ROOM)]
    assert cli.main(argv) == cli.TASK_FAILED_EXIT == 5
    out = capsys.readouterr().out
    assert re.search(r"localization lost at [\d.]+ s: the drive is halted", out), out
    assert f"note: the map was saved in the room of seed {SEED}; this is seed {WRONG_ROOM}" in out
    assert watch.moved < START_MOTION and not watch.contact


@needs_mujoco
def test_a_route_goes_to_each_place_in_turn_and_says_so(first_session, capsys):
    """The same place twice: the second leg is reached on its first step, from where the first
    left the robot."""
    argv = ["--map", str(first_session), "--go-to", "dock", "--go-to", "dock", "--headless"]
    assert cli.main([*argv, "--seed", str(SEED)]) == 0
    out = capsys.readouterr().out
    first = re.search(r"go_to task 1 of 2 \(dock\) succeeded: reached \((\d+) steps\)", out)
    assert first, out
    assert "go_to task 2 of 2 (dock) succeeded: reached (1 steps)" in out
    assert REACHED_LINE.search(out), out


@needs_mujoco
def test_a_lost_leg_halts_the_drive_and_skips_the_rest_of_the_route(first_session, capsys):
    argv = ["--map", str(first_session), "--go-to", "dock", "--go-to", "dock", "--headless"]
    assert cli.main([*argv, "--seed", str(WRONG_ROOM)]) == cli.TASK_FAILED_EXIT
    out = capsys.readouterr().out
    assert re.search(r"go_to task 1 of 2 \(dock\) failed: localization lost", out), out
    assert re.search(r"go_to stop accepted", out), out
    assert re.search(r"go_to task 2 of 2 \(dock\) skipped: an earlier task failed", out), out
    assert re.search(r"localization lost at [\d.]+ s: the drive is halted", out), out


@needs_mujoco
def test_a_start_one_metre_off_is_lost_or_settles_on_the_truth_before_moving(
    first_session, monkeypatch, capsys
):
    watch = watching(monkeypatch)
    argv = ["--map", str(first_session), "--go-to", "dock", "--headless", "--seed", str(SEED)]
    status = cli.main([*argv, "--start-error", "1,0,0"])
    out = capsys.readouterr().out
    assert not watch.contact
    if status == cli.TASK_FAILED_EXIT:
        assert "localization lost" in out and watch.moved < START_MOTION, out
    else:
        assert status == 0 and watch.settled is not None, out
        error, moved = watch.settled
        assert error <= SETTLED_ERROR and moved <= START_MOTION


@needs_mujoco
def test_a_place_the_map_refuses_at_the_go_to_ends_the_run_before_it_moves(
    tmp_path, monkeypatch, capsys
):
    """An open map the size of the room, its place against the box's edge."""
    path = small_map(tmp_path / "m.npz", {"dock": (0.05, 2.5, 0.0)}, size=5)
    monkeypatch.setattr(cli, "run_arbitrated", None)  # nothing runs
    argv = ["--map", str(path), "--go-to", "dock", "--headless", "--seed", str(SEED)]
    assert cli.main(argv) == cli.TASK_FAILED_EXIT
    assert "cannot go to dock: the map refuses the place (too_close)" in capsys.readouterr().out


@needs_mujoco
def test_a_route_whose_later_place_the_map_refuses_ends_before_the_robot_moves(
    tmp_path, monkeypatch, capsys
):
    """The map is frozen, so every place of a route is checked before the robot starts."""
    places = {"dock": (2.5, 2.5, 0.0), "wall": (0.05, 2.5, 0.0)}
    path = small_map(tmp_path / "m.npz", places, size=5)
    monkeypatch.setattr(cli, "run_arbitrated", None)  # nothing runs
    argv = ["--map", str(path), "--go-to", "dock", "--go-to", "wall", "--headless"]
    assert cli.main([*argv, "--seed", str(SEED)]) == cli.TASK_FAILED_EXIT
    assert "cannot go to wall: the map refuses the place (too_close)" in capsys.readouterr().out


@needs_mujoco
def test_a_start_off_the_map_is_refused_by_the_filter_and_the_run_ends(tmp_path, capsys):
    """Room 10008's start lies outside a 2 x 2 m map: MCL has nowhere to draw its particles."""
    path = small_map(tmp_path / "m.npz")
    argv = ["--map", str(path), "--go-to", "dock", "--headless", "--seed", str(SEED)]
    assert cli.main(argv) == cli.TASK_FAILED_EXIT
    err = capsys.readouterr().err
    assert "cannot start the go-to to dock:" in err
    assert "could not draw its particles" in err


@needs_mujoco
def test_the_go_to_is_told_the_start_moved_by_the_error_on_a_noise_stream_of_its_own(
    tmp_path, monkeypatch, capsys
):
    """The session builds the robot on the room's third stream (``localize_stream``: spawn key
    ``(2,)``, beside the layout's and the exploring robot's) and tells the go-to the room's start
    plus ``--start-error`` (its ``=`` form, for a negative first number)."""
    path = small_map(tmp_path / "m.npz", size=5)
    seeds, starts = [], []
    real_build = cli.SimHardware.build

    def build(*args, seed, **kwargs):
        seeds.append(seed)
        return real_build(*args, seed=seed, **kwargs)

    def going_to(hardware, saved, place, start):
        starts.append(np.asarray(start, dtype=float))
        raise ValueError("told where it starts")

    monkeypatch.setattr(cli.SimHardware, "build", build)
    monkeypatch.setattr(localize_module, "going_to", going_to)
    argv = ["--map", str(path), "--go-to", "dock", "--headless", "--seed", str(SEED)]
    assert cli.main([*argv, "--start-error=-0.5,0.25,0.1"]) == cli.TASK_FAILED_EXIT
    assert "told where it starts" in capsys.readouterr().err
    assert [(seed.entropy, seed.spawn_key) for seed in seeds] == [(SEED, (2,))]
    layout, _ = cli.room(SEED, None)
    assert starts[0] == pytest.approx(np.asarray(layout.start, dtype=float) + (-0.5, 0.25, 0.1))


@needs_mujoco
@needs_video
def test_a_go_to_can_be_recorded(first_session, mujoco_gl, tmp_path, capsys):
    """Cut short by ``--seconds`` before it arrives: no SLAM map to inset, and how it stood."""
    video = tmp_path / "go.mp4"
    argv = ["--record", str(video), "--seconds", "0.5", "--fps", "10", "--size", "160x120"]
    status = cli.main([*argv, "--map", str(first_session), "--go-to", "dock", "--seed", str(SEED)])
    out = capsys.readouterr().out
    assert status == cli.TASK_FAILED_EXIT and video.exists(), out
    assert re.search(r"went to dock: still (settling|driving) when the run ended at 0\.5 s", out)


# --- Places the save refuses ---------------------------------------------------------------------


@needs_mujoco
def test_a_place_too_close_to_a_wall_is_refused_and_nothing_written(tmp_path, capsys):
    """5 cm from the room's west edge, where the footprint never fits, however the run ends."""
    path = tmp_path / "m.npz"
    argv = ["--explore", "--headless", "--seed", str(SEED), "--save-map", str(path)]
    assert cli.main([*argv, "--place", "wall=0.05,2.5"]) == cli.MAP_NOT_SAVED_EXIT
    err = capsys.readouterr().err
    assert (
        f"map not saved to {path}: place 'wall' at (0.05, 2.50) is closer to a wall than the "
        "robot's footprint" in err
    )
    assert list(tmp_path.iterdir()) == []


def short_exploration(monkeypatch, max_steps=3):
    """``--explore`` on a real SLAM session whose exploration times out after ``max_steps``."""
    monkeypatch.setattr(
        explore_module,
        "exploring_session",
        lambda sim, start, arena: SlamSession.build(
            sim.lidar.sensor,
            sim.encoders.odometry,
            dataclasses.replace(exploring_params(sim, start, arena), max_steps=max_steps),
        ),
    )


@needs_mujoco
def test_here_follows_the_keys_that_drove_on_after_exploring(tmp_path, monkeypatch, capsys):
    """SLAM runs for the whole run (the maintainer's, 2026-12-24): the keys drive through the end
    and on, and ``here`` is where SLAM has the robot when the map is saved, not refused."""
    short_exploration(monkeypatch)
    keys = tmp_path / "away.keys"
    keys.write_text(
        "0.1 back*2  # before the exploration times out, reversing on after, away from the wall\n",
        encoding="utf-8",
    )
    path = tmp_path / "m.npz"
    argv = ["--explore", "--headless", "--seconds", "3", "--keys", str(keys)]
    status = cli.main([*argv, "--save-map", str(path), "--place", "dock=here"])
    assert status == 0, capsys.readouterr().err
    assert "dock" in SavedMap.load(path).places


@needs_mujoco
def test_a_place_given_by_its_position_is_saved_with_the_map(tmp_path, monkeypatch, capsys):
    short_exploration(monkeypatch)
    path = tmp_path / "m.npz"
    argv = ["--explore", "--headless", "--seed", str(SEED), "--save-map", str(path)]
    x, y = (float(v) for v in cli.room(SEED, None)[0].start[:2])
    assert cli.main([*argv, "--place", f"origin={x},{y}"]) == 0
    assert SavedMap.load(path).places["origin"] == pytest.approx((x, y, 0.0))
