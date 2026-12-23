"""``python -m rl_hardware.virtual --map FILE.npz --go-to NAME``: a second session goes to a place
saved with the map of the first (``--explore --save-map FILE.npz --place NAME=...``), localizing on
that map with its own noise (:mod:`rl_hardware.virtual.localize`).

The two-session check runs on room 10008, with room 10009 as the wrong room and a 1 m start error
in 10008; room 10020 leaves a "here" the save refuses (no path, as the saved-maps probe found it),
and a place 5 cm from the room's edge is always too close to it (CHANGELOG.md, 2026-12-23)."""

import dataclasses
import math
import re

import numpy as np
import pytest

from rl_hardware.runtime.explore import ExploreStep
from rl_hardware.virtual import cli
from rl_hardware.virtual import explore as explore_module
from rl_hardware.virtual import localize as localize_module
from rl_hardware.virtual.explore import exploring_params
from rl_hardware.virtual.localize import Timed, going_params, localize_stream, outcome
from rl_navigation.mapping.grid import LIDAR_LOG_ODDS
from rl_navigation.mapping.saved_map import SavedMap
from tests.helpers import needs_mujoco, needs_video
from tests.virtual_helpers import hardware

MS = 1_000_000
SEED, WRONG_ROOM = 10008, 10009
# Metres from the place, true pose: the dev team's bound over the largest the PR 2b probe measured,
# 0.243 m over 142 goals reached in rooms 10000 to 10047 (the plan's 0.224 m was an earlier run's).
REACHED_BOUND = 0.30
SETTLED_ERROR, START_MOTION = 0.1, 0.05  # the maintainer's start-error rule (2026-12-23)
REACHED_LINE = re.compile(
    r"went to dock: reached at [\d.]+ s \(\d+ steps\); ([\d.]+) m from the place \(true pose\)"
)


def must_not_run(*args, **kwargs):
    raise AssertionError("a run started: the arguments were not refused")


def nothing_may_run(monkeypatch):
    """No robot can be built: every refusal here comes before one is. Every run, the viewer's too,
    builds its robot through ``SimHardware.build``, so an argument a refusal let through fails the
    test here rather than open MuJoCo's viewer and wait on it."""
    monkeypatch.setattr(cli, "VirtualRobot", must_not_run)
    monkeypatch.setattr(cli.SimHardware, "build", must_not_run)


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
        (["--map", "{map}"], "--map needs --go-to"),
        (["--map", "{map}", "--go-to", "dock", "--explore"], "not allowed with argument --explore"),
        (["--map", "{map}", "--go-to", "dock", "--demo"], "not allowed with argument --demo"),
        (["--start-error", "1,0,0"], "--start-error needs --map"),
        (["--headless", "--seconds", "1", "--place", "dock=here"], "--place needs --explore"),
        (["--headless", "--explore", "--place", "dock=here"], "--place needs --explore --save-map"),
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
        "map without go-to",
        "with explore",
        "with demo",
        "start error without map",
        "place without explore",
        "place without save-map",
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


class Ending:
    """A go-to step's stand-in, ended ``status`` after ``steps`` steps (or still under way)."""

    def __init__(self, status, ended=True, steps=40):
        self.status, self.ended, self.steps = status, ended, steps


@pytest.mark.parametrize(
    ("status", "ended", "line"),
    [
        ("lost", True, "localization lost at 4.0 s: the drive is stopped"),
        ("no_path", True, "no path to dock at 4.0 s: the drive is stopped"),
        ("timeout", True, "went to dock: not there after 40 steps, at 4.0 s: the drive is stopped"),
        ("refused:unobserved", True, "cannot go to dock: the map refuses the place (unobserved)"),
        ("driving", False, "went to dock: still driving when the run ended at 9.0 s"),
    ],
)
def test_a_go_to_that_did_not_reach_its_place_says_how_it_ended(status, ended, line):
    timed = Timed(Ending(status, ended))
    timed.ended_ns = 4_000_000_000 if ended else None
    assert outcome(timed, "dock", (1.0, 1.0, 0.0), (3.0, 3.0, 0.0), 9_000_000_000) == (line, False)


def test_a_go_to_that_reached_its_place_says_when_and_how_far_from_it_the_robot_stopped():
    timed = Timed(Ending("reached", steps=53))
    timed.ended_ns = 5_200_000_000
    line, reached = outcome(timed, "dock", (1.0, 1.0, 0.0), (1.03, 1.04, 2.0), 7_000_000_000)
    assert reached
    assert line == "went to dock: reached at 5.2 s (53 steps); 0.05 m from the place (true pose)"


def test_the_timed_step_keeps_the_first_tick_at_which_it_had_ended():
    class Inner(Ending):
        def __init__(self):
            super().__init__("driving", ended=False)

        def step(self, now_ns, sensors):
            self.ended = now_ns >= 200
            return None

    timed = Timed(Inner())
    for now in (0, 100, 200, 300):
        timed.step(now, None)
    assert timed.ended_ns == 200 and timed.ended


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
        loop = kwargs["sources"]["go_to"][1].loop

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


@pytest.fixture(scope="module")
def first_session(tmp_path_factory):
    """Room 10008 explored, its map saved with ``dock`` where the exploration ended."""
    path = tmp_path_factory.mktemp("places") / "m.npz"
    argv = ["--explore", "--headless", "--seed", str(SEED), "--save-map", str(path)]
    status = cli.main([*argv, "--place", "dock=here"])
    assert status == 0
    return path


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
def test_in_another_room_the_go_to_is_lost_without_moving(first_session, monkeypatch, capsys):
    watch = watching(monkeypatch)
    argv = ["--map", str(first_session), "--go-to", "dock", "--headless", "--seed", str(WRONG_ROOM)]
    assert cli.main(argv) == cli.TASK_FAILED_EXIT == 5
    out = capsys.readouterr().out
    assert re.search(r"localization lost at [\d.]+ s: the drive is stopped", out), out
    assert f"note: the map was saved in the room of seed {SEED}; this is seed {WRONG_ROOM}" in out
    assert watch.moved < START_MOTION and not watch.contact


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
def test_a_here_a_later_session_could_not_go_to_is_refused_and_nothing_written(tmp_path, capsys):
    """Room 10020's ``here`` has no path from the start (the saved-maps probe). Where a long
    exploration ends moves by millimetres between machines, and a few perturbed ends come out too
    close to a wall instead (review, 2026-12-23): the test holds only that the save refuses it."""
    path = tmp_path / "m.npz"
    argv = ["--explore", "--headless", "--seed", "10020", "--save-map", str(path)]
    assert cli.main([*argv, "--place", "dock=here"]) == cli.MAP_NOT_SAVED_EXIT
    assert f"map not saved to {path}: place 'dock' at (" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []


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
    """``--explore`` with a real exploring step that times out after ``max_steps`` steps."""
    monkeypatch.setattr(
        explore_module,
        "exploring_step",
        lambda sim, start, arena: ExploreStep.build(
            sim.lidar.sensor,
            sim.encoders.odometry,
            dataclasses.replace(exploring_params(sim, start, arena), max_steps=max_steps),
        ),
    )


@needs_mujoco
def test_here_is_refused_once_the_keys_drove_on_after_exploring(tmp_path, monkeypatch, capsys):
    """The keys drive through the end: the robot never comes to rest before the run ends (a
    headless run ends at rest, so the keys after rest are the unit tests' and the viewer's)."""
    short_exploration(monkeypatch)
    keys = tmp_path / "away.keys"
    keys.write_text(
        "0.1 forward*2  # before the exploration times out, driving on after\n", encoding="utf-8"
    )
    path = tmp_path / "m.npz"
    argv = ["--explore", "--headless", "--seconds", "3", "--keys", str(keys)]
    status = cli.main([*argv, "--save-map", str(path), "--place", "dock=here"])
    assert status == cli.MAP_NOT_SAVED_EXIT
    err = capsys.readouterr().err
    assert "before it came to rest after exploring, more than its stop takes" in err
    assert "'here' would be stale" in err
    assert not path.exists()


@needs_mujoco
def test_a_place_given_by_its_position_is_saved_with_the_map(tmp_path, monkeypatch, capsys):
    short_exploration(monkeypatch)
    path = tmp_path / "m.npz"
    argv = ["--explore", "--headless", "--seed", str(SEED), "--save-map", str(path)]
    x, y = (float(v) for v in cli.room(SEED, None)[0].start[:2])
    assert cli.main([*argv, "--place", f"start={x},{y}"]) == 0
    assert SavedMap.load(path).places["start"] == pytest.approx((x, y, 0.0))
