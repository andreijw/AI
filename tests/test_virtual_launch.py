"""rl_hardware.virtual.launch.launch_robot: a robot's own step and parts on the virtual robot.

The robot here is another project's: a step of its own, holding its own arbiter with the keys as one
source, and an extra actuator (a pan head) beside the virtual robot's parts. It uses public names only.
"""

import dataclasses
import re
import signal
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from rl_hardware.cli_args import INTERRUPTED
from rl_hardware.led import Pattern
from rl_hardware.runtime import ArbiterStep, AtStart, ExploreAgain, Priority, Sensors, run_virtual
from rl_hardware.virtual import launch, recording
from rl_hardware.virtual.hardware import SimHardware
from rl_hardware.virtual.key_script import KEYS, KeyEvent, parse_key_script
from rl_hardware.virtual.keys import KeySource, KeyTarget
from rl_hardware.virtual.launch import Assembly, Show, launch_robot
from tests.helpers import heeded, needs_mujoco, needs_video
from tests.test_virtual_teleop import built, raise_, viewer  # noqa: F401  (fixtures)
from tests.virtual_helpers import MS, must_not_run, params

TICK = 100 * MS
HEADLESS = Show(headless=True)
GUIDE = Path(__file__).parents[1] / "docs" / "external-robot-model.md"


class PanHead:
    """The robot's extra actuator: it records what it is told."""

    def __init__(self):
        self.values = []

    def command(self, value):
        self.values.append(value)


class PanRobot:
    """Another project's robot: ``assemble`` is what it hands :func:`launch_robot`.

    Args:
        ends_at_ns: When its step has ended its work, on the run's clock; None for never, with no
            ``ended`` in its assembly.
        fail_at_ns: When its step raises.
    """

    def __init__(self, ends_at_ns=None, fail_at_ns=None):
        self.ends_at_ns, self.fail_at_ns = ends_at_ns, fail_at_ns
        self.pan = PanHead()
        self.times, self.events, self.ranges = [], [], []
        self.hardware = self.layout = None

    def assemble(self, hardware, layout):
        self.hardware, self.layout = hardware, layout
        keys = KeySource(KeyTarget(), Pattern.blink(5.0, repeat=1), None)
        self._arbiter = ArbiterStep({"keys": (Priority.USER, keys)})
        bundle = dataclasses.replace(hardware.bundle, actuators={"pan": self.pan})
        return Assembly(bundle, self, None if self.ends_at_ns is None else self.ended)

    def ended(self):
        return self.times[-1:] >= [self.ends_at_ns]

    def step(self, now_ns, sensors):
        self.times.append(now_ns)
        self.ranges.append({name: reading.range_m for name, reading in sensors.ranges.items()})
        self.events += [(now_ns, event) for event in sensors.events]
        if self.fail_at_ns is not None and now_ns >= self.fail_at_ns:
            raise RuntimeError("the robot's own step failed")
        outputs = self._arbiter.step(now_ns, sensors)
        return dataclasses.replace(outputs, actuators={"pan": now_ns / 1e9})


def script(*lines):
    return parse_key_script("\n".join(lines))


@needs_mujoco
def test_a_key_script_drives_a_robots_own_step_and_its_extra_actuator_is_commanded():
    robot = PanRobot()
    keys = script("0.25 forward*2", "0.85 explore", "1.25 reset", "1.45 halt")
    assert (
        launch_robot(robot.assemble, params(), show=Show(seconds=2, headless=True), keys=keys) == 0
    )
    assert robot.events[:2] == [(300 * MS, KEYS["forward"])] * 2, "read at the next tick"
    (explored_ns, explored), (reset_ns, reset), halted = robot.events[2:]
    assert (explored_ns, type(explored)) == (900 * MS, ExploreAgain), "Insert is an event"
    assert (reset_ns, type(reset)) == (1300 * MS, AtStart), "and so is the viewer's Reset"
    assert halted == (1500 * MS, KEYS["halt"])
    assert robot.pan.values == pytest.approx([k / 10 for k in range(20)]), "told every tick"


@needs_mujoco
def test_the_robot_is_assembled_on_the_seeds_room_for_its_model_with_its_own_drive():
    robot = PanRobot()
    drive = params(max_wheel_speed=0.3)
    launch_robot(robot.assemble, drive, seed=7, show=Show(seconds=0.1, headless=True))
    expected, _ = launch.room(7, None)
    np.testing.assert_array_equal(robot.layout.start, expected.start)
    np.testing.assert_array_equal(
        robot.hardware.robot.arena.circle_centers, expected.arena.circle_centers
    )
    assert robot.hardware.robot.params == drive


@needs_mujoco
def test_the_sensors_noise_is_the_seeds_as_on_the_command_line():
    robot, expected = PanRobot(), PanRobot()
    show = Show(seconds=1, headless=True)
    launch_robot(robot.assemble, params(), seed=7, show=show)
    layout, noise = launch.room(7, None)
    with SimHardware.build(layout.arena, layout.start, params(), seed=noise) as hardware:
        assembly = expected.assemble(hardware, layout)
        run_virtual(assembly.step, assembly.bundle, hardware.robot, max_ns=1_000 * MS)
    assert any(robot.ranges) and robot.ranges == expected.ranges


@needs_mujoco
def test_a_headless_run_ends_when_the_robot_says_so():
    robot = PanRobot(ends_at_ns=5 * TICK)
    assert launch_robot(robot.assemble, params(), show=HEADLESS) == 0
    assert robot.times[-1] == 5 * TICK
    assert robot.hardware.robot.closed
    assert robot.hardware.robot.clock.now_ns() < 6 * TICK, "the clock can be read after the run"


@needs_mujoco
def test_a_robot_that_ends_before_the_last_key_runs_to_the_tick_after_it():
    robot = PanRobot(ends_at_ns=2 * TICK)
    show = Show(seconds=3, headless=True)
    assert launch_robot(robot.assemble, params(), show=show, keys=script("0.75 halt")) == 0
    assert robot.events == [(8 * TICK, KEYS["halt"])], "the key scripted after the end is read"
    assert robot.times[-1] <= 9 * TICK, "and the run then ends, well before its 3 s"


@needs_mujoco
def test_a_run_to_seconds_runs_the_world_on_to_it_with_the_drive_halted(built):  # noqa: F811
    robot = PanRobot()
    show = Show(seconds=1, headless=True)
    assert launch_robot(robot.assemble, params(), show=show, keys=script("0.1 forward*4")) == 0
    assert built.at(0.88).v > 0.15 and not built.at(0.88).halted, "driving until the last tick"
    assert built.samples[-1].time_s == pytest.approx(1.0) and built.samples[-1].halted


# --- Recorded -----------------------------------------------------------------------------------


@needs_video
@needs_mujoco
def test_a_recorded_run_has_every_frame_to_seconds_and_shows_the_sonars(
    mujoco_gl, tmp_path, capsys, monkeypatch
):
    recorders = []

    class Capture(recording.Recorder):
        def start(self, seconds):
            recorders.append(self)
            return super().start(seconds)

    monkeypatch.setattr(recording, "Recorder", Capture)
    robot = PanRobot()
    path = tmp_path / "pan.mp4"
    show = Show(seconds=0.5, record=path, fps=10, size=(160, 120))
    keys = script("0.1 forward*4 # off it goes")
    assert launch_robot(robot.assemble, params(), show=show, keys=keys) == 0
    assert path.stat().st_size > 0
    assert robot.hardware.robot.clock.now_ns() == 500 * MS, "the world ran to the last frame"
    assert recorders[0].caption == "off it goes"
    assert re.match(r"\s*0\.\d+ s  front \d", recorders[0].status()["sonars"])
    assert capsys.readouterr().out == f"wrote 5 frames to {path}\n", (
        "the rest is the robot's to print"
    )


def test_a_recordings_gl_backend_is_chosen_before_anything_is_built(monkeypatch, tmp_path):
    seen = []

    def first_build(*args):
        seen.append(launch.os.environ.get("MUJOCO_GL"))
        raise KeyboardInterrupt  # enough: leave before MuJoCo is needed

    monkeypatch.setenv("MUJOCO_GL", "restored after the test")
    monkeypatch.delenv("MUJOCO_GL")
    monkeypatch.setattr(launch.sys, "platform", "linux")
    monkeypatch.setattr(launch, "room", first_build)
    monkeypatch.setattr(launch, "require_imageio_ffmpeg", lambda extra: None)
    show = Show(seconds=1, record=tmp_path / "a.mp4")
    assert launch_robot(must_not_run, params(), show=show) == INTERRUPTED
    assert seen == ["egl"]


def test_a_recording_without_imageio_ffmpeg_is_refused_before_anything_is_built(
    monkeypatch, tmp_path
):
    def missing(extra):
        raise ImportError(f"install {extra}")

    monkeypatch.setattr(launch, "require_imageio_ffmpeg", missing)
    monkeypatch.setattr(launch, "room", must_not_run)
    with pytest.raises(ImportError, match="virtual extra"):
        launch_robot(must_not_run, params(), show=Show(seconds=1, record=tmp_path / "a.mp4"))


# --- In the viewer ------------------------------------------------------------------------------


@needs_mujoco
def test_the_viewer_stays_open_on_an_ended_robot_until_it_is_closed(built, viewer):  # noqa: F811
    viewer(keys=[(0.55, ["halt"])], close_s=1.0)
    robot = PanRobot(ends_at_ns=2 * TICK)
    assert launch_robot(robot.assemble, params()) == 0
    assert [event for _, event in robot.events] == [KEYS["halt"]], "a key pressed after the end"
    assert 0.9 <= built.samples[-1].time_s < 1.3, "it ran on until the window closed"
    assert built.robots[0].closed and built.robots[0].board.held == frozenset()


@needs_mujoco
def test_without_a_display_the_viewer_is_refused_before_anything_is_built(monkeypatch, capsys):
    monkeypatch.setattr(launch.sys, "platform", "linux")
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    monkeypatch.setattr(SimHardware, "build", must_not_run)
    assert launch_robot(must_not_run, params()) == launch.NO_DISPLAY_EXIT
    assert "no display" in capsys.readouterr().err


# --- What goes wrong ----------------------------------------------------------------------------


@needs_mujoco
def test_a_step_that_raises_ends_the_run_with_the_motors_released(built):  # noqa: F811
    robot = PanRobot(fail_at_ns=5 * TICK)
    show = Show(seconds=3, headless=True)
    with pytest.raises(RuntimeError, match="the robot's own step failed"):
        launch_robot(robot.assemble, params(), show=show, keys=script("0.1 forward*4"))
    assert built.samples[-1].v > 0.1, "it was driving"
    assert robot.hardware.robot.drive.halted
    assert built.robots[0].closed and built.robots[0].board.held == frozenset()


@needs_video
@needs_mujoco
def test_a_recorded_step_that_raises_leaves_a_video_that_opens(mujoco_gl, tmp_path):
    import imageio_ffmpeg

    path = tmp_path / "failed.mp4"
    show = Show(seconds=3, record=path, fps=10, size=(160, 120))
    with pytest.raises(RuntimeError, match="the robot's own step failed"):
        launch_robot(PanRobot(fail_at_ns=5 * TICK).assemble, params(), show=show)
    reader = imageio_ffmpeg.read_frames(str(path))
    next(reader)
    assert sum(1 for _ in reader) >= 5, "the frames until it failed"


@needs_mujoco
def test_an_assembly_that_raises_closes_the_robot(built):  # noqa: F811
    def assemble(hardware, layout):
        raise RuntimeError("no such pan head")

    with pytest.raises(RuntimeError, match="no such pan head"):
        launch_robot(assemble, params(), show=HEADLESS)
    assert built.robots[0].closed and built.robots[0].board.held == frozenset()


@needs_mujoco
def test_a_headless_run_that_nothing_would_end_is_refused(built):  # noqa: F811
    robot = PanRobot()
    with pytest.raises(ValueError, match="seconds.*ended"):
        launch_robot(robot.assemble, params(), show=HEADLESS)
    assert robot.times == [] and built.robots[0].closed


@needs_mujoco
def test_ctrl_c_ends_the_run_with_its_status_and_the_motors_released(built, capsys):  # noqa: F811
    built.scheduled.append((300 * MS, raise_(KeyboardInterrupt())))
    robot = PanRobot()
    assert (
        launch_robot(robot.assemble, params(), show=Show(seconds=2, headless=True)) == INTERRUPTED
    )
    assert "interrupted" in capsys.readouterr().err
    assert built.robots[0].closed and built.robots[0].board.held == frozenset()


def exits_on_sigterm(seen, show):
    seen.scheduled.append((300 * MS, lambda: signal.raise_signal(signal.SIGTERM)))
    with heeded([signal.SIGTERM]), pytest.raises(SystemExit) as raised:
        launch_robot(PanRobot().assemble, params(), show=show, keys=script("0.1 forward*4"))
    assert raised.value.code == 128 + signal.SIGTERM
    robot = seen.robots[0]
    assert robot.drive.halted and robot.closed and robot.board.held == frozenset()


@needs_mujoco
def test_a_signal_that_ends_a_program_stops_the_robot_first(built):  # noqa: F811
    exits_on_sigterm(built, Show(seconds=2, headless=True))


@needs_video
@needs_mujoco
def test_a_signal_during_a_recording_stops_the_robot_and_leaves_a_video(
    built,  # noqa: F811
    mujoco_gl,
    tmp_path,
):
    import imageio_ffmpeg

    path = tmp_path / "cut.mp4"
    exits_on_sigterm(built, Show(seconds=2, record=path, fps=10, size=(160, 120)))
    reader = imageio_ffmpeg.read_frames(str(path))
    next(reader)
    assert sum(1 for _ in reader) >= 3, "the frames until the signal"


@needs_mujoco
def test_a_model_that_breaks_the_contract_is_refused_with_its_status(tmp_path, capsys):
    model = tmp_path / "no_robot.xml"
    model.write_text("<mujoco/>", encoding="utf-8")
    status = launch_robot(must_not_run, params(), robot_xml=model, show=HEADLESS)
    assert status == launch.MODEL_REFUSED_EXIT
    assert "the robot model was refused" in capsys.readouterr().err


LATE = [KeyEvent(2_000 * MS, ("halt",), "")]
UNSORTED = [*LATE, KeyEvent(100 * MS, ("forward",), "")]


@pytest.mark.parametrize(
    ("show", "keys", "drive", "message"),
    [
        (Show(seconds=1, headless=True), LATE, {}, "a key at 2 s, after the 1 s run"),
        (Show(seconds=1, headless=True), UNSORTED, {}, "a key at 2 s, after the 1 s run"),
        (HEADLESS, LATE, {}, "keys.*needs seconds"),
        (Show(seconds=1, record="nowhere/a.mp4"), [], {}, "no folder nowhere"),
        (HEADLESS, [], {"watchdog_ns": 150 * MS}, "at least 200 ms, got 150 ms"),
    ],
)
def test_a_run_that_cannot_work_is_refused_before_anything_is_built(
    monkeypatch, show, keys, drive, message
):
    monkeypatch.setattr(launch, "room", must_not_run)
    with pytest.raises(ValueError, match=message):
        launch_robot(must_not_run, params(**drive), show=show, keys=keys)


@pytest.mark.parametrize("given", [str, Path])
def test_an_existing_recording_is_never_overwritten(monkeypatch, tmp_path, given):
    path = tmp_path / "kept.mp4"
    path.write_bytes(b"kept")
    monkeypatch.setattr(launch, "room", must_not_run)
    with pytest.raises(ValueError, match="already exists"):
        launch_robot(must_not_run, params(), show=Show(seconds=1, record=given(path)))
    assert path.read_bytes() == b"kept"


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"seconds": 0}, "Show seconds must be a positive"),
        ({"seconds": float("nan")}, "Show seconds must be a positive"),
        ({"fps": -1}, "Show fps must be a positive"),
        ({"size": (161, 120)}, "must be even and at least 64"),
        ({"size": (160, 62)}, "must be even and at least 64"),
        ({"record": "a.mp4"}, "record needs seconds"),
    ],
)
def test_show_refuses_settings_out_of_range(settings, message):
    with pytest.raises(ValueError, match=message):
        Show(**settings)


def guides_code(language):
    return re.findall(rf"```{language}\n(.*?)```", GUIDE.read_text(encoding="utf-8"), re.DOTALL)


def guides_example():
    (example,) = (code for code in guides_code("python") if "launch_robot" in code)
    return example


@needs_mujoco
def test_the_guides_example_runs_as_written(tmp_path):
    model, head, motor = guides_code("xml")
    model = model.replace('<body name="left_wheel"', f'{head}<body name="left_wheel"')
    model = model.replace("</actuator>", f"{motor}</actuator>")
    (tmp_path / "my_robot.xml").write_text(model, encoding="utf-8")
    (tmp_path / "my_robot.py").write_text(guides_example(), encoding="utf-8")

    run = subprocess.run(
        [sys.executable, "my_robot.py", "--headless"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert (run.returncode, run.stdout, run.stderr) == (0, "exit status 0\n", "")


@pytest.mark.parametrize("start_ns", [0, 3_600_000 * MS], ids=["virtual", "robot"])
def test_the_guides_step_drives_from_its_first_tick_whatever_the_clock_says(start_ns):
    # run_robot's clock is the machine's, far from 0 when a run starts.
    names = {}
    exec(guides_example().partition("\nshow = ")[0], names)  # its classes, without the run
    step = names["MyRobot"]()
    commands = [step.step(start_ns + k * TICK, Sensors()).command for k in range(30)]
    assert commands[:20] == [(0.2, 0.0)] * 20 and set(commands[20:]) <= {None, (0.0, 0.0)}
