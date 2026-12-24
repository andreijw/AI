"""python -m rl_hardware.virtual without --explore, on the robot runtime: the keys behind the command
arbiter, at the runner's 100 ms tick, run with run_virtual on SimHardware.

The robot is observed through the fixtures of tests/test_virtual_teleop.py, whose characterisation
tests hold whichever loop runs the keys; the tests here pin what the runtime changed on purpose.
"""

import re
import sys

import numpy as np
import pytest

from rl_hardware.runtime import Inbox, Outputs, RunParams
from rl_hardware.runtime.arbiter import Priority
from rl_hardware.virtual import cli, recording
from rl_hardware.virtual.hardware import SimHardware
from rl_hardware.virtual.key_script import KEYS
from rl_hardware.virtual.robot import default_params
from rl_hardware.virtual.world import build_world, robot_geometry
from rl_navigation.sim.layouts import generate_layout
from tests.helpers import documented_drive_settings, needs_mujoco, needs_video
from tests.test_virtual_teleop import built, script  # noqa: F401  (fixtures)
from tests.virtual_helpers import MS, TEST_MODEL

SONAR_LINE = re.compile(r" *(\d+\.\d\d) s  \w+ \d+\.\d\d m")
DECISION_LINE = re.compile(r" *\d+\.\d\d s  \S+ (drive|stop|resume) ")


def sonar_times(out):
    return [float(match.group(1)) for line in out.splitlines() if (match := SONAR_LINE.match(line))]


def decision_lines(out):
    return [line for line in out.splitlines() if DECISION_LINE.match(line)]


def drive_config(tmp_path, watchdog_ms=250):
    path = tmp_path / "robot.toml"
    text = documented_drive_settings().replace("watchdog_ms = 250", f"watchdog_ms = {watchdog_ms}")
    path.write_text(text, encoding="utf-8")
    return str(path)


# --- What the arbiter and the tick change -----------------------------------------------------------


@needs_mujoco
def test_the_plain_run_prints_the_arbiters_decisions(capsys):
    assert cli.main(["--demo", "--headless"]) == 0
    assert decision_lines(capsys.readouterr().out) == [
        "   0.50 s  keys drive accepted: took the drive",
        "   8.50 s  keys stop accepted: halted",
        "   8.50 s  keys drive ended: stopped by keys",
        "  11.00 s  keys resume accepted: resumed",
        "  12.00 s  keys drive accepted: took the drive",
        "  17.50 s  keys stop accepted: halted",
        "  17.50 s  keys drive ended: stopped by keys",
    ]


@needs_mujoco
def test_an_untouched_run_prints_no_decisions(capsys):
    assert cli.main(["--headless", "--seconds", "1", "--seed", "1"]) == 0
    assert decision_lines(capsys.readouterr().out) == [], "idling at (0, 0) decides nothing"


@needs_mujoco
def test_sonar_lines_come_every_300_ms_with_three_sonars(capsys):
    assert cli.main(["--headless", "--seconds", "2", "--seed", "1"]) == 0
    assert sonar_times(capsys.readouterr().out) == pytest.approx([0.2, 0.5, 0.8, 1.1, 1.4, 1.7])


@needs_mujoco
def test_a_one_sonar_robot_prints_a_line_every_tick(capsys):
    assert cli.main(["--headless", "--seconds", "2", "--robot-xml", str(TEST_MODEL)]) == 0
    assert sonar_times(capsys.readouterr().out) == pytest.approx([k / 10 for k in range(20)])


@needs_mujoco
def test_end_does_not_stop_the_drive_under_a_250_ms_watchdog(built, tmp_path):  # noqa: F811
    # The documented settings file: a 250 ms watchdog. The LED's pattern plays 400 ms; it used to
    # block the loop that fed the drive, which then stopped for about 0.16 s.
    keys = script(tmp_path, "0.5 forward*4\n2.0 blink\n")
    argv = ["--headless", "--seconds", "3", "--seed", "1", "--keys", keys]
    assert cli.main([*argv, "--drive-config", drive_config(tmp_path)]) == 0
    assert any(sample.lit for sample in built.between(2.0, 2.5)), "the LED blinked"
    lowest = min(sample.v for sample in built.between(1.0, 2.9))
    assert lowest > 0.15, f"the drive slowed to {lowest} m/s while the LED blinked"


@pytest.mark.parametrize(
    "mode", [["--headless", "--seconds", "1"], ["--headless", "--explore"], ["--seconds", "1"]]
)
def test_a_watchdog_under_200_ms_is_refused_in_every_mode(monkeypatch, capsys, tmp_path, mode):
    monkeypatch.setattr(SimHardware, "build", None)  # nothing may run
    monkeypatch.setattr(cli, "VirtualRobot", None)
    with pytest.raises(SystemExit) as exit_info:
        cli.main([*mode, "--drive-config", drive_config(tmp_path, watchdog_ms=150)])
    assert exit_info.value.code == 2
    assert "at least 200 ms, got 150 ms" in capsys.readouterr().err


@needs_mujoco
def test_a_key_reaches_the_drive_within_150_ms(built, tmp_path):  # noqa: F811
    # Off the tick grid: read at the next tick (0.4 s), sent after that tick's sonar reading.
    keys = script(tmp_path, "0.333 forward*4\n")
    assert cli.main(["--headless", "--seconds", "1", "--seed", "1", "--keys", keys]) == 0
    moving = next(sample.time_s for sample in built.samples if sample.v > 0.0)
    assert moving <= 0.333 + 0.150, f"the drive started at {moving} s"


@needs_mujoco
def test_a_timed_run_ends_halted_with_the_world_at_seconds(built, tmp_path):  # noqa: F811
    keys = script(tmp_path, "0.1 forward*4\n")
    assert cli.main(["--headless", "--seconds", "2", "--seed", "1", "--keys", keys]) == 0
    assert not built.at(1.8).halted and built.at(1.8).v > 0.15, "driving until the last tick"
    assert built.samples[-1].time_s == pytest.approx(2.0), "the world ran to --seconds"
    assert built.samples[-1].halted, "the run ends with the drive halted"


@needs_video
@needs_mujoco
def test_plain_arbiter_lines_go_to_stdout_not_the_caption(mujoco_gl, capsys, tmp_path, monkeypatch):
    recorders = []

    class Capture(recording.Recorder):
        def start(self, seconds):
            recorders.append(self)
            return super().start(seconds)

    monkeypatch.setattr(recording, "Recorder", Capture)
    keys = script(tmp_path, "0.15 forward*2\n")
    path = tmp_path / "drive.mp4"
    argv = ["--record", str(path), "--seconds", "0.5", "--fps", "10", "--size", "160x120"]
    assert cli.main([*argv, "--seed", "2", "--keys", keys]) == 0
    assert "   0.20 s  keys drive accepted: took the drive" in capsys.readouterr().out
    shown = recorders[0].status()["sonars"]
    assert SONAR_LINE.match(shown), f"the caption shows the sonars, not the arbiter: {shown}"


@needs_video
@needs_mujoco
def test_an_explore_run_cut_by_seconds_records_seconds_times_fps_frames(
    mujoco_gl, capsys, tmp_path
):
    path = tmp_path / "explore.mp4"
    argv = ["--record", str(path), "--seconds", "0.5", "--fps", "30", "--size", "160x120"]
    assert cli.main([*argv, "--explore", "--seed", "2"]) == 0
    assert f"wrote 15 frames to {path}" in capsys.readouterr().out


# --- run_arbitrated --------------------------------------------------------------------------------


class Constant:
    """A source that asks for the same command every tick."""

    def __init__(self, command):
        self.command = command

    def step(self, now_ns, sensors):
        return Outputs(command=self.command)


@needs_mujoco
def test_the_sources_come_after_the_keys_in_the_order_given(capsys):
    # The keys and a second user source both start asking on the first tick: at equal priority the
    # later in the order takes the drive, so the source given comes after the keys.
    layout = generate_layout(np.random.default_rng(1))
    params = default_params(robot_geometry(build_world(cli.CHECK_ROOM, None)))
    with SimHardware.build(layout.arena, layout.start, params, seed=1) as hardware:
        inbox = Inbox()
        inbox.post(KEYS["forward"])
        cli.run_arbitrated(
            hardware,
            0.25,
            sources={"planner": (Priority.USER, Constant((0.1, 0.0)))},
            inbox=inbox,
            decisions=sys.stdout,
        )
    lines = decision_lines(capsys.readouterr().out)
    assert lines[0] == "   0.00 s  planner drive accepted: took the drive", lines


@needs_mujoco
def test_until_ends_the_run_before_seconds_without_running_the_world_on():
    # A run ended by until() stops there: the world is not run on, halted, to seconds.
    layout = generate_layout(np.random.default_rng(1))
    params = default_params(robot_geometry(build_world(cli.CHECK_ROOM, None)))
    with SimHardware.build(layout.arena, layout.start, params, seed=1) as hardware:
        clock = hardware.robot.clock
        cli.run_arbitrated(hardware, 3.0, until=lambda: clock.now_ns() >= 500 * MS)
        ended = clock.now_ns()
    assert 500 * MS <= ended < 1000 * MS, f"the run went on to {ended / 1e9} s"


def test_a_source_may_not_take_the_keys_name():
    with pytest.raises(ValueError, match="keys"):
        cli.run_arbitrated(None, 1.0, sources={"keys": (Priority.AUTONOMY, Constant((0.0, 0.0)))})


# --- The runner's watchdog rule -------------------------------------------------------------------


def test_the_runner_needs_a_watchdog_of_two_periods():
    from rl_hardware.runtime import check_watchdog

    check_watchdog(200 * MS)
    check_watchdog(100 * MS, RunParams(period_ns=50 * MS))
    with pytest.raises(ValueError, match=r"at least 200 ms"):
        check_watchdog(200 * MS - 1)
    with pytest.raises(
        ValueError, match=r"every 100 ms needs a drive watchdog of at least 200 ms, got 150"
    ):
        check_watchdog(150 * MS)
    with pytest.raises(ValueError, match=r"at least 600 ms, got 500 ms"):
        check_watchdog(500 * MS, RunParams(period_ns=300 * MS))
