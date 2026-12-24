"""``python -m rl_hardware.virtual --explore --go-to ...``: one SLAM session that explores the room,
then goes to poses on the map it has built and back to the start (the Behaviour layer's PR 5a).

The refusals run without MuJoCo; the runs need it (CI's Virtual Robot job)."""

import dataclasses
import re

import pytest

from rl_hardware.runtime.explore import SlamSession
from rl_hardware.virtual import cli
from rl_hardware.virtual import explore as explore_module
from rl_hardware.virtual.explore import exploring_params
from tests.helpers import needs_mujoco
from tests.virtual_helpers import nothing_may_run

SEED = 10008
CENTRE = "2.75,2.75"  # near room 10008's middle, observed once it is explored
OFF_MAP = "9,9"  # past the arena's edge


def refused(argv, capsys):
    with pytest.raises(SystemExit) as exit_info:
        cli.main(argv)
    assert exit_info.value.code == 2
    return capsys.readouterr().err


@pytest.mark.parametrize(
    ("argv", "complaint"),
    [
        (["--headless", "--seconds", "1", "--go-to", "start"], "--go-to needs --map or --explore"),
        (["--explore", "--headless", "--go-to", "kitchen"], "X,Y[,THETA] or start"),
        (["--explore", "--headless", "--go-to", "1"], "X,Y[,THETA] or start"),
        (["--explore", "--headless", "--go-to", "1,nan"], "must be finite"),
        (["--explore", "--headless", "--go-to", "1,2,3,4"], "X,Y[,THETA] or start"),
    ],
    ids=["neither map nor explore", "a name", "one number", "not finite", "four numbers"],
)
def test_a_leg_out_of_place_or_ill_formed_is_refused_before_anything_runs(
    argv, complaint, monkeypatch, capsys
):
    nothing_may_run(monkeypatch)
    assert re.search(re.escape(complaint), refused(argv, capsys))


@pytest.mark.parametrize(
    ("text", "leg"),
    [
        ("start", ("start", "start")),
        ("2.5,1", ("2.5,1", (2.5, 1.0, 0.0))),
        ("2.5,1,0.5", ("2.5,1,0.5", (2.5, 1.0, 0.5))),
    ],
)
def test_a_leg_is_start_or_a_pose_named_as_written(text, leg):
    from rl_hardware.runtime.explore import parse_leg

    assert parse_leg(text) == leg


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
def test_after_a_timed_out_exploration_a_leg_off_the_map_is_refused_and_halts(monkeypatch, capsys):
    """A budget run out still runs the legs (the maintainer's, 2026-12-24); a place
    the map refuses (past the arena's edge) fails its leg at the start, which halts the drive
    and exits with 5; the exploration's line gives the time it ended, not the run's end."""
    short_exploration(monkeypatch)
    argv = ["--explore", "--headless", "--seed", str(SEED), "--go-to", OFF_MAP]
    status = cli.main([*argv, "--go-to", "start"])
    out = capsys.readouterr().out
    assert status == cli.TASK_FAILED_EXIT, out
    assert re.search(r"explore task 1 of 3 \(room\) timed out: the explorer's budget ran out", out)
    assert f"explore task 2 of 3 ({OFF_MAP}) failed: the map refuses the place" in out
    assert "explore task 3 of 3 (start) skipped: an earlier task failed" in out
    assert "explore stop accepted: halted" in out
    assert f"cannot go to {OFF_MAP}: the map refuses the place" in out
    ended = re.search(r"([\d.]+) s  explore task 1 of 3 \(room\) timed out", out)
    assert ended is not None, out
    assert re.search(rf"exploration timeout at {float(ended.group(1)):.1f} s \(\d+ steps\)", out)


@needs_mujoco
def test_the_robot_explores_goes_to_the_centre_and_comes_back_to_the_start(capsys):
    argv = ["--explore", "--headless", "--seed", str(SEED), "--go-to", CENTRE, "--go-to", "start"]
    status = cli.main(argv)
    out = capsys.readouterr().out
    assert status == 0, out
    assert re.search(r"explore task 1 of 3 \(room\) succeeded: complete \(\d+ steps\)", out)
    assert re.search(rf"explore task 2 of 3 \({CENTRE}\) succeeded: reached \(\d+ steps\)", out)
    assert re.search(r"explore task 3 of 3 \(start\) succeeded: reached \(\d+ steps\)", out)
    distance = re.search(r"went to start: reached at [\d.]+ s \(\d+ steps\); ([\d.]+) m", out)
    assert distance is not None, out
    assert float(distance.group(1)) < 0.25, "within the arrival radius, by the simulator's pose"
