"""python -m rl_hardware.virtual without --explore: driving the virtual robot from the keys.

The characterisation tests in the first part drive the command line from outside, the way a person or a
key script does, and observe the robot. They must hold whichever loop runs the keys (the frame loop
that sent the keys' target to the drive, or the robot runtime's 100 ms tick behind the command arbiter):
each check sits in the middle of a phase of the drive, far from the times a key changes it.
"""

import contextlib
import dataclasses
import math
from types import SimpleNamespace

import numpy as np
import pytest

from rl_hardware.virtual import cli, launch
from rl_hardware.virtual.robot import VirtualRobot
from tests.helpers import needs_mujoco, needs_video
from tests.virtual_helpers import MS, mujoco

SAMPLE_NS = 20 * MS


@dataclasses.dataclass(frozen=True)
class Sample:
    """What the robot was doing at ``time_s``."""

    time_s: float
    left: float
    right: float
    halted: bool
    lit: bool
    pose: np.ndarray

    @property
    def v(self):
        return (self.left + self.right) / 2


class Built:
    """The virtual robots a command line built, each sampled every :data:`SAMPLE_NS`, and the
    actions to schedule on the first one's clock when it is built."""

    def __init__(self):
        self.robots = []
        self.samples = []
        self.scheduled = []  # (time_ns, action) for the first robot built

    def at(self, seconds):
        """The sample nearest ``seconds``."""
        return min(self.samples, key=lambda sample: abs(sample.time_s - seconds))

    def between(self, start_s, end_s):
        return [sample for sample in self.samples if start_s <= sample.time_s <= end_s]


@pytest.fixture
def built(monkeypatch):
    """Every :class:`VirtualRobot` the command line builds, sampled as it runs.

    This wraps the public class's constructor: it is the one point that every way the command line
    runs the robot goes through (a bare robot, or the runtime's hardware bundle around one), so the
    tests observe the robot without naming how the command line drives it.
    """
    seen = Built()
    real_init = VirtualRobot.__init__

    def init(self, *args, **kwargs):
        real_init(self, *args, **kwargs)
        first = not seen.robots
        seen.robots.append(self)
        if not first:
            return
        led = next(iter(self.led_pins.values()), None)

        def sample():
            writes = [write.value for write in self.chip.writes if write.offset == led]
            left, right = self.drive.speeds
            seen.samples.append(
                Sample(
                    self.clock.now_ns() / 1e9,
                    left,
                    right,
                    self.drive.halted,
                    bool(writes and writes[-1]),
                    self.true_pose(),
                )
            )

        self.every(SAMPLE_NS, sample)
        for time_ns, action in seen.scheduled:
            self.clock.schedule(time_ns, action)

    monkeypatch.setattr(VirtualRobot, "__init__", init)
    return seen


def script(tmp_path, text):
    path = tmp_path / "drive.keys"
    path.write_text(text, encoding="utf-8")
    return str(path)


def heading_distance(sample, start):
    """How far ``sample``'s pose is from ``start``'s, along ``start``'s heading."""
    x, y, theta = start
    return (sample.pose[0] - x) * math.cos(theta) + (sample.pose[1] - y) * math.sin(theta)


# --- The demo drive -----------------------------------------------------------------------------

STILL = 0.005  # m/s


@needs_mujoco
def test_the_demo_drives_its_timeline(built):
    # The demo script (demo.keys): forward*4 at 0.5 s, blink at 3, left*3 at 4.5, right*3 at 7,
    # halt at 8.5, forward*5 (ignored) at 9.5, resume at 11, back*2 at 12, forward*2 left*6 at 14.5,
    # halt at 17.5.
    assert cli.main(["--demo", "--headless"]) == 0
    at = built.at
    assert abs(at(0.3).v) < STILL and not at(0.3).halted, "still before the first key"
    assert at(1.0).v == pytest.approx(0.2, abs=0.01) and not at(1.0).halted, "Up x4: 0.2 m/s"
    assert any(sample.lit for sample in built.between(3.0, 3.4)), "End blinks the LED from 3 s"
    assert not at(3.6).lit, "the blink is over"
    assert at(3.6).v == pytest.approx(0.2, abs=0.01), "the drive kept going while it blinked"
    assert at(5.5).right > at(5.5).left > 0.05, "Left x3: a curve to the left"
    assert at(7.5).left == pytest.approx(at(7.5).right, abs=0.01) and at(7.5).v > 0.15, "straight"
    for seconds in (9.0, 10.0):
        assert at(seconds).halted and abs(at(seconds).v) < STILL, f"halted at {seconds} s"
    assert not at(11.5).halted and abs(at(11.5).v) < STILL, "Up x5 while halted was dropped"
    assert at(13.0).v == pytest.approx(-0.1, abs=0.01), "Down x2: backward at 0.1 m/s"
    assert abs(at(16.0).v) < 0.01 and at(16.0).right - at(16.0).left > 0.1, "a spin on the spot"
    assert at(18.0).halted and abs(at(18.0).v) < STILL, "halted at the end"


@needs_mujoco
def test_the_demo_ends_where_it_always_has(built):
    # Measured on Windows (2026-12-22): (1.5765, 3.4582, -1.5205) with the frame loop and
    # (1.5722, 3.4553, -1.4997) on the robot runtime's 100 ms tick; CI's Linux Virtual Robot job
    # gave the frame loop inside these bounds and the runtime the same (1.5722, 3.4553, -1.4997)
    # (2026-12-23), so x keeps 5.7 mm of its 10 mm on both.
    assert cli.main(["--demo", "--headless"]) == 0
    end = built.samples[-1]
    assert end.pose[:2] == pytest.approx((1.5765, 3.4582), abs=0.01)
    assert end.pose[2] == pytest.approx(-1.5205, abs=0.05)


@needs_video
@needs_mujoco
def test_a_recorded_run_has_seconds_times_fps_frames(mujoco_gl, capsys, tmp_path):
    path = tmp_path / "run.mp4"
    argv = ["--record", str(path), "--seconds", "0.5", "--fps", "30", "--size", "160x120"]
    assert cli.main(argv) == 0
    assert f"wrote 15 frames to {path}" in capsys.readouterr().out, "frames to 14/30 s"


@needs_mujoco
def test_motion_keys_pressed_while_halted_are_dropped(built, tmp_path):
    # The last line puts the arrows and the resume on one tick: arrows read while halted, then Home.
    keys = script(tmp_path, "0.1 halt\n0.2 forward*4\n0.3 forward*4 resume\n")
    assert cli.main(["--headless", "--seconds", "1", "--seed", "1", "--keys", keys]) == 0
    start = built.samples[0].pose
    assert not built.at(0.6).halted, "Home resumed the drive"
    for sample in built.samples:
        assert np.linalg.norm(sample.pose[:2] - start[:2]) < 0.002, f"moved at {sample.time_s} s"


@needs_mujoco
def test_end_blinks_the_led_twice(built, tmp_path):
    keys = script(tmp_path, "0.2 blink\n")
    assert cli.main(["--headless", "--seconds", "1", "--seed", "1", "--keys", keys]) == 0
    robot = built.robots[0]
    led = next(iter(robot.led_pins.values()))
    values = [write.value for write in robot.chip.writes if write.offset == led]
    rises = sum(
        after and not before for before, after in zip([False, *values[:-1]], values, strict=True)
    )
    assert rises == 2, f"the LED's writes: {values}"


# --- The viewer ---------------------------------------------------------------------------------


class FakeViewer:
    """MuJoCo's passive viewer without a window, on the robot's virtual time: it presses each of
    ``keys``, ``(seconds, names)``, once its time has come, resets the simulation (as its Simulation
    panel's Reset does, inside ``sync``) at ``reset_s``, and closes at ``close_s``."""

    def __init__(self, built, keys=(), reset_s=None, close_s=None):
        self.built, self.keys, self.reset_s, self.close_s = built, list(keys), reset_s, close_s
        self.callback = self.model = self.data = None
        self.cam = SimpleNamespace()

    def launch(self, model, data, key_callback):
        self.model, self.data, self.callback = model, data, key_callback
        return self

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return None

    def lock(self):
        return contextlib.nullcontext()

    def now_s(self):
        return self.built.robots[0].clock.now_ns() / 1e9

    def sync(self):
        if self.reset_s is not None and self.now_s() >= self.reset_s:
            self.reset_s = None
            mujoco().mj_resetData(self.model, self.data)

    def is_running(self):
        while self.keys and self.keys[0][0] <= self.now_s():
            _, names = self.keys.pop(0)
            for name in names:
                self.callback(cli.KEYS[name])
        return self.close_s is None or self.now_s() < self.close_s


@pytest.fixture
def viewer(built, monkeypatch):
    """Make a :class:`FakeViewer` the command line's viewer: ``viewer(keys=..., ...)``."""
    import mujoco.viewer

    monkeypatch.setenv("DISPLAY", ":99")  # a display, on Linux; Windows always has one
    monkeypatch.setattr(launch, "paced", lambda viewer, robot: viewer.sync)  # no wall-clock wait

    def make(**kwargs):
        fake = FakeViewer(built, **kwargs)
        monkeypatch.setattr(mujoco.viewer, "launch_passive", fake.launch)
        return fake

    return make


@needs_mujoco
def test_the_viewers_arrow_keys_drive_the_robot(built, viewer):
    viewer(keys=[(0.0, ["forward"] * 4), (1.0, ["left"] * 3)])
    assert cli.main(["--seed", "1", "--seconds", "2"]) == 0
    start = built.samples[0].pose
    assert heading_distance(built.at(0.9), start) > 0.1, "Up x4 drives it forward"
    turned = built.at(1.9).pose[2] - built.at(1.1).pose[2]
    assert math.remainder(turned, math.tau) > 0.2, "Left x3 turns it counter-clockwise"


@needs_mujoco
def test_a_viewer_reset_puts_the_robot_back_and_it_drives_on(built, viewer):
    viewer(keys=[(0.0, ["forward"] * 4)], reset_s=1.0)
    assert cli.main(["--seed", "1", "--seconds", "2"]) == 0
    start = built.samples[0].pose
    assert heading_distance(built.at(0.95), start) > 0.1, "it drove before the reset"
    back = built.at(1.03).pose
    assert np.linalg.norm(back[:2] - start[:2]) < 0.02, "the reset put it back at its start"
    assert heading_distance(built.at(1.9), start) > 0.1, "it drives on from its start"


@needs_mujoco
def test_closing_the_viewer_ends_with_0_and_the_motors_released(built, viewer):
    viewer(keys=[(0.0, ["forward"] * 4)], close_s=1.0)
    assert cli.main(["--seed", "1"]) == 0
    robot = built.robots[0]
    assert built.samples[-1].time_s < 1.3, "the run ended when the window closed"
    assert robot.closed and robot.board.held == frozenset(), "the motors were released"


# --- Ending by a signal -------------------------------------------------------------------------


def raise_(stop):
    def action():
        raise stop

    return action


@needs_mujoco
def test_ctrl_c_ends_the_run_with_130_and_the_motors_released(built, capsys):
    built.scheduled.append((300 * MS, raise_(KeyboardInterrupt())))
    assert cli.main(["--headless", "--seconds", "2", "--seed", "1"]) == cli.INTERRUPTED == 130
    err = capsys.readouterr().err
    assert "interrupted" in err and "Traceback" not in err
    robot = built.robots[0]
    assert robot.closed and robot.board.held == frozenset(), "the motors were released"


@needs_mujoco
def test_ctrl_break_ends_the_run_with_149_and_the_motors_released(built):
    # Ctrl-Break on Windows, SIGBREAK (21): exit_on_signals raises SystemExit(128 + 21).
    built.scheduled.append((300 * MS, raise_(SystemExit(149))))
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["--headless", "--seconds", "2", "--seed", "1"])
    assert exit_info.value.code == 149
    robot = built.robots[0]
    assert robot.closed and robot.board.held == frozenset(), "the motors were released"
