"""``python -m rl_hardware.voice listen --drive``: voice commands on the MOTORplate, here simulated at
its pins (rl_hardware.motorplate_sim). Nothing on a real header is touched.

The loop and the drive's control thread run on the monotonic clock, in real time; the plate has a
virtual clock of its own, as two threads may not share one. Every test of an exit first sees the
wheels turn: a run that starts halted ends stopped whatever the exit does.
"""

import contextlib
import io
import os
import shlex
import signal
import sys
import threading

import pytest

from rl_hardware import motor_guardian
from rl_hardware.audio.microphone import MicrophoneError
from rl_hardware.fake_gpio import VirtualClock
from rl_hardware.gpio import LineBusyError
from rl_hardware.linux_gpio import MonotonicClock
from rl_hardware.motorplate import MotorPlate
from rl_hardware.motorplate_sim import SimulatedPlate
from rl_hardware.motors import MotorError
from rl_hardware.spi import SpiError
from rl_hardware.voice import cli
from rl_hardware.voice.fake_speech import ScriptedRecognizer
from rl_hardware.voice.speech import Transcript
from tests.voice_doubles import ClockMicrophone

MS = 1_000_000
SPEED = 0x33
SETTINGS = {"watchdog_ms": 200, "period_ms": 20}


def write_config(path, **overrides):
    times = {**SETTINGS, **overrides}
    path.write_text(
        "[drive]\nmax_wheel_speed = 0.4\nmax_accel = 10.0\nright_inverted = true\n"
        + "".join(f"{key} = {value}\n" for key, value in times.items())
        + "[odometry]\nwheel_base = 0.2\n"
        "[motorplate]\nleft_channel = 2\nright_channel = 3\naddress = 0\n"
    )
    return str(path)


class Robot:
    """The tool's world: a simulated plate, a scripted recogniser and a silent microphone.

    ``when_driving`` runs once, in a microphone read, when both wheels turn; ``on_print`` likewise in
    a print. ``duties`` holds the wheels' at every read, and ``at_close`` at each microphone close.
    """

    def __init__(self, tmp_path, script, *, when_driving=None, on_print=None, fail_reopen=False):
        self.config = write_config(tmp_path / "robot.toml")
        self.sim = SimulatedPlate(VirtualClock())
        self.clock = MonotonicClock()
        self.script = script
        self.when_driving, self.on_print = when_driving, on_print
        self.fail_reopen = fail_reopen
        self.order, self.duties, self.at_close = [], [], []
        self.mics, self.said = [], []
        self.no_guardian, self.lose_guardian = None, False
        self.told, self.beats, self.guardian_ended = [], 0, []
        self.out, self.err = self.Out(self), io.StringIO()

    class Out(io.StringIO):
        def __init__(self, robot):
            super().__init__()
            self.robot = robot

        def write(self, text):
            robot = self.robot
            if robot.on_print is not None and robot.both_turning():
                act, robot.on_print = robot.on_print, None
                act(robot)
            return super().write(text)

    def wheels(self):
        return self.sim.device.duty(3), self.sim.device.duty(4)

    def both_turning(self):
        return all(self.wheels())

    def open_board(self, config, clock):
        self.order.append("board")
        assert config.address == 0 and clock is self.clock
        return MotorPlate.on_chip(
            self.sim.chip, self.sim.spi, self.sim.clock, self.sim.frame_offset
        )

    @contextlib.contextmanager
    def open_guardian(self, config):
        assert config.address == 0
        self.order.append("guardian")
        if self.no_guardian is not None:
            raise self.no_guardian
        yield self
        self.guardian_ended.append((self.sim.spi.closed, self.wheels()))

    # What motor_guardian.guarded needs of a guardian.
    def armed(self):
        self.told.append("armed")

    def driving(self):
        if "driving" not in self.told:  # asked before every write
            self.told.append("driving")

    def resting(self):
        self.told.append("resting")

    def beat(self):
        if self.lose_guardian:
            raise MotorError("The motor guardian is gone")
        self.beats += 1

    def failed(self, error):
        self.told.append(str(error))

    def closed(self):
        self.told.append("closed")

    def open_recognizer(self, model, settings):
        self.order.append("model")
        start = self.clock.now_ns()
        scripted = ScriptedRecognizer(
            [Transcript(text, conf, True, start + at * MS) for at, text, conf in self.script]
        )
        robot = self

        class Recognizer:
            def accept(self, frame):
                said, robot.said = robot.said, []
                return [*said, *scripted.accept(frame)]

            def reset(self):
                scripted.reset()

        return Recognizer()

    def hear_now(self, text):
        """The next frame recognised holds ``text``."""
        self.said.append(Transcript(text, 0.9, True, self.clock.now_ns()))

    def open_microphone(self, args, clock):
        self.order.append("microphone")
        if self.mics and self.fail_reopen:
            raise MicrophoneError("the microphone is gone")
        robot = self

        class Mic(ClockMicrophone):
            def read(self, samples):
                robot.duties.append(robot.wheels())
                if robot.when_driving is not None and robot.both_turning():
                    act, robot.when_driving = robot.when_driving, None
                    act(robot)
                return super().read(samples)

            def close(self):
                if not self.closed:
                    robot.at_close.append(robot.wheels())
                super().close()

        self.mics.append(Mic(clock))
        return self.mics[-1]

    def run(self, *argv, seconds="1"):
        return cli.main(
            ["listen", "--drive", "--drive-config", self.config, "--model", "unused"]
            + ["--seconds", seconds, *argv],
            open_recognizer=self.open_recognizer,
            open_microphone=self.open_microphone,
            open_board=self.open_board,
            open_guardian=self.open_guardian,
            clock=self.clock,
            out=self.out,
            err=self.err,
        )

    def lines(self, action):
        return [line for line in self.out.getvalue().splitlines() if f"s  {action}" in line]

    def drove(self):
        return any(all(pair) for pair in self.duties)

    def assert_stopped(self):
        assert self.wheels() == (0.0, 0.0)
        assert self.sim.spi.closed and self.sim.frame_offset not in self.sim.chip.held
        assert all(mic.closed for mic in self.mics)


DRIVE = [(60, "robot resume", 0.9), (140, "robot forward", 0.9)]


def test_resume_then_a_command_drives_both_wheels_and_stop_halts_them(tmp_path):
    robot = Robot(tmp_path, [*DRIVE, (600, "stop", None)])
    assert robot.run() == 0, robot.err.getvalue()
    assert robot.order == ["model", "guardian", "board", "microphone"], (
        "no backlog, no plate held for it, and none opened without a guardian"
    )
    left, right = max(robot.duties, key=lambda pair: abs(pair[0]))
    assert left == pytest.approx(0.5, abs=0.01) and right == pytest.approx(-0.5, abs=0.01)
    (halt,) = robot.lines("halt")
    assert "stop heard" in halt and "left +0.00 right +0.00" in halt
    assert robot.duties[-1] == (0.0, 0.0), "stopped by the halt, before the end"
    assert "left +0.50 right -0.50" in robot.out.getvalue(), "the duties written, signs and all"
    robot.assert_stopped()


def test_it_starts_halted_so_a_first_command_moves_nothing(tmp_path):
    robot = Robot(tmp_path, [(60, "robot forward", 0.9)])
    assert robot.run(seconds="0.5") == 0
    assert 'say "robot resume" first' in robot.lines("ignore")[0]
    assert set(robot.duties) == {(0.0, 0.0)}


def test_the_banner_says_the_motors_are_live_how_to_start_and_how_to_recover(tmp_path):
    robot = Robot(tmp_path, [])
    assert robot.run("--wake-word", "rover", seconds="0.1") == 0
    out = robot.out.getvalue()
    assert "DRY RUN" not in out
    assert out.startswith("LIVE: ")
    assert 'say "rover resume"' in out
    python = shlex.quote(sys.executable)  # the system's python has no rl_hardware
    stop = f"{python} -m rl_hardware.motorplate_cli stop --address 0"
    assert f"cut the supply, or: kill -9 {os.getpid()}\n" in out, (
        "to paste; the guardian does the rest"
    )
    assert f"If a wheel still turns: {stop}\n" in out


def test_the_banner_is_flushed_so_a_pipe_shows_it_before_the_wheels_turn(tmp_path):
    robot = Robot(tmp_path, [])
    flushed = []
    robot.out.flush = lambda: flushed.append((robot.out.getvalue(), list(robot.order)))
    assert robot.run(seconds="0.1") == 0
    text, opened = flushed[0]
    assert text.startswith("LIVE: ") and "kill -9" in text and opened == []


def test_a_turn_ends_with_its_lease_and_the_loop_goes_on(tmp_path):
    robot = Robot(tmp_path, [DRIVE[0], (140, "robot turn left", 0.9)])
    assert robot.run(seconds="2.6") == 0
    assert robot.drove()
    assert robot.lines("lease_end")
    assert robot.duties[-1] == (0.0, 0.0)


def raises(error):
    def act(robot):
        raise error

    return act


def sends(name):
    def act(robot):
        number = signal.Signals[name]
        assert callable(signal.getsignal(number)), f"{name} is not handled"
        os.kill(os.getpid(), number)

    return act


POSIX = pytest.mark.skipif(os.name != "posix", reason="needs POSIX signals")
EXITS = {
    "microphone": ("when_driving", raises(MicrophoneError("device unplugged")), 1),
    "recogniser": ("when_driving", raises(RuntimeError("decoder failed")), 1),
    "closed_output": ("on_print", raises(BrokenPipeError("gone")), 1),
    "ctrl_c": ("when_driving", sends("SIGINT"), 130),
    "ctrl_c_in_a_print": ("on_print", sends("SIGINT"), 130),
    "kill_in_a_print": ("on_print", sends("SIGTERM"), 143),
    "lost_terminal": ("when_driving", sends("SIGHUP"), 129),
    "ctrl_backslash": ("when_driving", sends("SIGQUIT"), 131),
    "ctrl_z": ("when_driving", sends("SIGTSTP"), 148),
}


@POSIX
@pytest.mark.parametrize(("where", "act", "code"), EXITS.values(), ids=EXITS)
def test_every_exit_stops_the_wheels_before_the_microphone_closes(tmp_path, where, act, code):
    """Closing arecord can take 2.5 s: a robot must not drive on meanwhile."""
    robot = Robot(tmp_path, DRIVE, **{where: act})
    try:
        got = robot.run(seconds="3")
    except SystemExit as exit_:
        got = exit_.code
    assert got == code, robot.err.getvalue()
    assert robot.when_driving is None and robot.on_print is None, "it happened"
    assert robot.drove()
    assert robot.at_close == [(0.0, 0.0)]
    robot.assert_stopped()


def test_the_end_of_the_run_in_mid_command_stops_the_wheels_first(tmp_path):
    robot = Robot(tmp_path, DRIVE)
    assert robot.run(seconds="0.6") == 0
    assert all(robot.duties[-1]), "still driving when the time was up"
    assert robot.at_close == [(0.0, 0.0)]
    robot.assert_stopped()


def test_after_lost_audio_nothing_moves_until_a_resume_and_a_new_command(tmp_path):
    script = [*DRIVE, (700, "robot forward", 0.9), (900, "robot resume", 0.9)]
    robot = Robot(tmp_path, script, when_driving=lambda r: r.mics[0].lose(4000))
    assert robot.run(seconds="1.3") == 0
    assert robot.drove() and len(robot.mics) == 2
    assert robot.at_close[0] == (0.0, 0.0)
    assert len(robot.lines("resume")) == 2 and len(robot.lines("move")) == 1
    reopened = next(i for i, pair in enumerate(robot.duties) if all(pair)) + 20
    assert set(robot.duties[reopened:]) == {(0.0, 0.0)}, "the resume alone moves nothing"


def test_a_resume_heard_with_the_lost_audio_does_not_count(tmp_path):
    def lose_audio_around_a_resume(robot):
        robot.mics[0].lose(4000)
        robot.hear_now("robot resume")

    script = [*DRIVE, (900, "robot forward", 0.9)]
    robot = Robot(tmp_path, script, when_driving=lose_audio_around_a_resume)
    assert robot.run(seconds="1.3") == 0
    assert len(robot.lines("resume")) == 2, "it was heard"
    assert len(robot.lines("move")) == 1 and 'say "robot resume" first' in robot.out.getvalue()
    assert robot.duties[-1] == (0.0, 0.0)


def test_a_microphone_that_cannot_be_reopened_ends_the_run_stopped(tmp_path):
    robot = Robot(tmp_path, DRIVE, when_driving=lambda r: r.mics[0].lose(4000), fail_reopen=True)
    assert robot.run(seconds="3") == 1
    assert "the microphone is gone" in robot.err.getvalue()
    assert robot.drove()
    robot.assert_stopped()


def test_a_failed_motor_write_ends_the_run_with_its_cause(tmp_path):
    """The drive's control thread dies of it: without a check the loop would go on reporting moves
    that drive nothing."""

    def break_the_bus(robot):
        peer = robot.sim.spi.peer

        def broken(tx):
            if tx[1:2] == bytes([SPEED]):
                raise SpiError("the SPI write failed")
            return peer(tx)

        robot.sim.spi.connect(broken)

    robot = Robot(tmp_path, [*DRIVE, (900, "robot back", 0.9)], when_driving=break_the_bus)
    started = robot.clock.now_ns()
    assert robot.run(seconds="5") == 1
    assert robot.clock.now_ns() - started < 2_000 * MS, "at once, not at the end of the run"
    assert "the SPI write failed" in robot.err.getvalue()
    assert len(robot.lines("move")) == 1
    robot.assert_stopped()


def test_a_motor_write_that_hangs_ends_the_run_with_the_motors_stopped_first(tmp_path):
    """The plate's close takes the bus over: it must not wait for the microphone's."""
    go_on = threading.Event()

    def hang_the_bus(robot):
        peer = robot.sim.spi.peer

        def hung(tx):
            if tx[1:2] == bytes([SPEED]):
                go_on.wait(20)
            return peer(tx)

        robot.sim.spi.connect(hung)

    robot = Robot(tmp_path, DRIVE, when_driving=hang_the_bus)
    try:
        assert robot.run(seconds="10") == 1
        assert "has not returned" in robot.err.getvalue()
        assert robot.drove() and robot.at_close == [(0.0, 0.0)]
        robot.assert_stopped()
    finally:
        go_on.set()


def test_a_plate_something_holds_is_reported_and_no_microphone_opens(tmp_path):
    robot = Robot(tmp_path, [])

    @contextlib.contextmanager
    def busy(config, clock):
        raise LineBusyError("FRAME is held by someone")
        yield

    robot.open_board = busy
    assert robot.run() == 1
    assert "held by someone" in robot.err.getvalue() and robot.mics == []


@pytest.mark.parametrize(
    ("argv", "settings", "message"),
    [
        (["--wav", "clip.wav"], {}, "--wav"),
        (["--min-confidence", "0.59"], {}, "--min-confidence"),
        (["--stop-word", "banana"], {}, "stop"),
        ([], {"watchdog_ms": 99}, "watchdog_ms"),
        ([], {"watchdog_ms": 301}, "watchdog_ms"),
        ([], {"period_ms": 51}, "period_ms"),
    ],
)
def test_what_would_weaken_a_stop_is_refused_before_anything_opens(
    tmp_path, capsys, argv, settings, message
):
    config = write_config(tmp_path / "robot.toml", **settings)
    with pytest.raises(SystemExit) as raised:
        cli.main(
            ["listen", "--drive", "--drive-config", config, "--model", "unused", *argv],
            open_recognizer=pytest.fail,
            open_microphone=pytest.fail,
            open_board=pytest.fail,
            open_guardian=pytest.fail,
        )
    assert raised.value.code == 2
    assert message in capsys.readouterr().err


@pytest.mark.parametrize(
    "settings",
    [{"watchdog_ms": 100}, {"watchdog_ms": 300}, {"period_ms": 50}],
    ids=lambda s: "_".join(f"{k}_{v}" for k, v in s.items()),
)
def test_the_limits_themselves_are_accepted(tmp_path, settings):
    robot = Robot(tmp_path, [])
    robot.config = write_config(tmp_path / "limits.toml", **settings)
    argv = ["--stop-word", "stop", "--stop-word", "freeze", "--min-confidence", "0.6"]
    assert robot.run(*argv, seconds="0.1") == 0


def test_without_drive_no_board_is_opened(tmp_path):
    robot = Robot(tmp_path, DRIVE)
    code = cli.main(
        ["listen", "--drive-config", robot.config, "--model", "unused", "--seconds", "0.1"],
        open_recognizer=robot.open_recognizer,
        open_microphone=robot.open_microphone,
        open_board=pytest.fail,
        open_guardian=pytest.fail,
        clock=robot.clock,
        out=robot.out,
        err=robot.err,
    )
    assert code == 0 and robot.out.getvalue().startswith("DRY RUN")


def test_the_guardian_sees_every_write_and_a_clean_close(tmp_path):
    robot = Robot(tmp_path, DRIVE)
    assert robot.run(seconds="0.6") == 0
    assert robot.told == ["armed", "driving", "resting", "closed"]
    assert robot.beats >= 2 * 0.5 / 0.020 * 0.8, "two wheels, every 20 ms, moving or not"
    assert robot.guardian_ended == [(True, (0.0, 0.0))], "it outlives the plate"


def test_without_a_guardian_nothing_is_driven(tmp_path):
    robot = Robot(tmp_path, DRIVE)
    robot.no_guardian = MotorError("The motor guardian was not ready")
    assert robot.run() == 1
    assert "guardian was not ready" in robot.err.getvalue()
    assert robot.order == ["model", "guardian"] and robot.mics == []


def test_a_lost_guardian_ends_the_run_with_the_wheels_stopped(tmp_path):
    def lose(robot):
        robot.lose_guardian = True

    robot = Robot(tmp_path, DRIVE, when_driving=lose)
    started = robot.clock.now_ns()
    assert robot.run(seconds="5") == 1
    assert robot.clock.now_ns() - started < 2_000 * MS
    assert "guardian is gone" in robot.err.getvalue() and robot.drove()
    robot.assert_stopped()


def test_a_plate_something_holds_is_never_armed(tmp_path):
    robot = Robot(tmp_path, [])
    robot.sim.chip.request_output(robot.sim.frame_offset, False, "someone")
    assert robot.run() == 1
    assert robot.told == [], "the guardian must not stop motors this run never held"


def test_the_real_guardian_is_the_motor_guardian_of_the_configured_address(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(motor_guardian, "started", seen.append)
    text = tmp_path / "robot.toml"
    write_config(text)
    text.write_text(text.read_text().replace("address = 0", "address = 3"))
    cli.open_guardian(cli.load_drive_config(text))
    assert seen == [3]


def test_the_real_board_is_the_orin_nanos_plate_at_the_configured_address(tmp_path, monkeypatch):
    from rl_hardware import orin_nano_motorplate

    seen = []
    monkeypatch.setattr(
        orin_nano_motorplate, "open_motorplate", lambda clock, **kw: seen.append((clock, kw))
    )
    text = (tmp_path / "robot.toml").with_suffix(".toml")
    write_config(text)
    text.write_text(text.read_text().replace("address = 0", "address = 3"))
    clock = VirtualClock()
    cli.open_board(cli.load_drive_config(text), clock)
    ((used, options),) = seen
    assert used is clock and options["address"] == 3
    assert "voice" in options["consumer"]
