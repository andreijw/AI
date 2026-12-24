"""``python -m rl_hardware.voice listen --drive``: voice commands on the MOTORplate, here simulated at
its pins (rl_hardware.motorplate_sim). Nothing on a real header is touched.

Most tests run the tool on a virtual clock in one thread: the drive ticks on it (``ticks_on``, as on
the virtual robot) and the listener hears the frames in the runner's wait (``listen_in_the_wait``)
while the microphone's reads advance it, so they are exact and take no real time. What needs the
drive's own control thread or the listener's (a Ctrl-C, a motor write that hangs, a listener that
fails or hangs) runs in real time on a clock that leaves out the pauses of a busy machine
(``PauseSkippingClock``), and the tests of a stall on the monotonic clock, as the tool does. The plate
has a virtual clock of its own: two clocks, as two threads may not share one. Every test of an exit
first sees the wheels turn: a run that starts halted ends stopped whatever the exit does.
"""

import contextlib
import ctypes
import io
import os
import re
import shlex
import signal
import sys
import threading
import time
from pathlib import Path

import pytest

from rl_hardware import motor_guardian
from rl_hardware.audio.microphone import MicrophoneError
from rl_hardware.drive import THREAD_NAME as DRIVE_THREAD
from rl_hardware.fake_gpio import VirtualClock
from rl_hardware.gpio import LineBusyError
from rl_hardware.linux_gpio import MonotonicClock
from rl_hardware.motorplate import MotorPlate
from rl_hardware.motorplate_sim import SimulatedPlate
from rl_hardware.motors import MotorError
from rl_hardware.spi import SpiError
from rl_hardware.voice import cli
from rl_hardware.voice.fake_speech import ScriptedRecognizer
from rl_hardware.voice.listener import LISTENER_FAILING
from rl_hardware.voice.listener import THREAD_NAME as LISTENER_THREAD
from rl_hardware.voice.speech import Transcript
from tests import voice_doubles
from tests.helpers import heeded, needs_posix_signals
from tests.voice_doubles import ClockMicrophone, PauseSkippingClock, listen_in_the_wait

MS = 1_000_000
SPEED = 0x33
LIBC = pytest.mark.skipif(os.name != "posix", reason="stall_the_process calls libc's usleep")
STALL_S = 0.4  # longer than the lag at which the loop halts (VoiceSettings.max_lag_ns, 0.25 s)


def stall_the_process(seconds):
    """Stop every thread for ``seconds``, as a garbage collection does: libc's usleep through
    ``ctypes.PyDLL``, which keeps the GIL (POSIX only)."""
    ctypes.PyDLL(None).usleep(round(seconds * 1e6))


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

    With ``drive``, a command such as "robot forward", someone says "robot resume" and that command
    until both wheels turn (and ``on_print``, if given, has run), as they would if the loop had
    halted: it does when a busy machine stalls it for 0.25 s. ``script`` is then timed from the read
    that first saw the wheels turn, else from the first frame.

    ``when_driving`` runs once, in a microphone read, when both wheels turn; ``on_print`` likewise in
    a print. ``duties`` holds the wheels' at every read and at that print, and ``at_close`` at each
    microphone close.
    """

    def __init__(
        self,
        tmp_path,
        script=(),
        *,
        drive=None,
        when_driving=None,
        on_print=None,
        fail_reopen=False,
        clock=None,
    ):
        self.stall_at_read = None  # every thread stalls STALL_S after this read, counted from 1
        self.config = write_config(tmp_path / "robot.toml")
        self.sim = SimulatedPlate(VirtualClock())
        self.clock = clock or VirtualClock()
        self.script, self.drive = script, drive
        # When a read first saw both wheels turn, and how much had been printed by then.
        self.turned_ns, self.printed_before = None, 0
        self.when_driving, self.on_print = when_driving, on_print
        self.fail_reopen = fail_reopen
        self.order, self.duties, self.at_close = [], [], []
        self.mics, self.said = [], []
        self.no_guardian, self.lose_guardian = None, False
        self.told, self.beats, self.guardian_ended = [], 0, []
        # The recogniser hangs this long in its next frame, noting the time and the wheels.
        self.hang_ns, self.hung = 0, []
        self.out, self.err = self.Out(self), io.StringIO()

    class Out(io.StringIO):
        def __init__(self, robot):
            super().__init__()
            self.robot = robot

        def write(self, text):
            robot = self.robot
            if robot.on_print is not None and robot.both_turning():
                act, robot.on_print = robot.on_print, None
                robot.duties.append(robot.wheels())  # a read may not have seen them turn yet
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
        robot = self

        def hears(script, start_ns):
            return ScriptedRecognizer(
                [Transcript(text, conf, True, start_ns + at * MS) for at, text, conf in script]
            )

        class Recognizer:
            scripted = None
            starting = robot.drive is not None

            def accept(self, frame):
                if robot.hang_ns:
                    robot.hang()
                said, robot.said = robot.said, []
                if self.scripted is None:
                    script = until_driving(robot.drive) if self.starting else robot.script
                    self.scripted = hears(script, frame.timestamp_ns)
                if self.starting and robot.turned_ns is not None:
                    self.scripted, self.starting = hears(robot.script, robot.turned_ns), False
                return [*said, *self.scripted.accept(frame)]

            def reset(self):
                self.scripted.reset()

        return Recognizer()

    def hang(self):
        """Hang in the recogniser for ``hang_ns``, noting the time and the wheels every 5 ms."""
        end_ns, self.hang_ns = self.clock.now_ns() + self.hang_ns, 0
        self.hung.append((self.clock.now_ns(), self.wheels()))
        while self.clock.now_ns() < end_ns:
            time.sleep(0.005)
            self.hung.append((self.clock.now_ns(), self.wheels()))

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
                if robot.turned_ns is None and robot.on_print is None and robot.both_turning():
                    robot.turned_ns = robot.clock.now_ns()
                    robot.printed_before = len(robot.out.getvalue())
                if robot.when_driving is not None and robot.both_turning():
                    act, robot.when_driving = robot.when_driving, None
                    act(robot)
                frame = super().read(samples)
                if len(robot.duties) == robot.stall_at_read:
                    stall_the_process(STALL_S)
                return frame

            def close(self):
                if not self.closed:
                    robot.at_close.append(robot.wheels())
                super().close()

        self.mics.append(Mic(clock))
        return self.mics[-1]

    def ticking(self):
        """``main``'s ``start_drive`` and ``start_listening`` on a virtual clock, at the config's
        period (one thread: the drive ticks as the microphone's reads in the runner's wait advance
        the clock); none on a real one, where both run on threads of their own."""
        if not isinstance(self.clock, VirtualClock):
            return {}
        period_ns = cli.load_drive_config(Path(self.config)).params.period_ns
        return {
            "start_drive": ticks_on(self.clock, period_ns),
            "start_listening": listen_in_the_wait,
        }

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
            **self.ticking(),
        )

    def lines(self, action, *, since_driving=False):
        text = self.out.getvalue()[self.printed_before if since_driving else 0 :]
        return [line for line in text.splitlines() if f"s  {action}" in line]

    def drove(self):
        return any(all(pair) for pair in self.duties)

    def assert_stopped(self):
        assert self.wheels() == (0.0, 0.0)
        assert self.sim.spi.closed and self.sim.frame_offset not in self.sim.chip.held
        assert all(mic.closed for mic in self.mics)


FORWARD = "robot forward"


def ticks_on(clock, period_ns):
    """``listen``'s ``start_drive`` for a virtual clock: the drive ticks every ``period_ns`` of its
    time, in the thread that advances it, as on the virtual robot. What a tick raises comes out of
    the wait that ran it."""

    def start(drive):
        def tick():
            drive.tick()
            clock.schedule(clock.now_ns() + period_ns, tick)

        clock.schedule(clock.now_ns() + period_ns, tick)
        return lambda: True

    return start


def until_driving(command):
    """A resume and ``command``, again every 400 ms: the first pair will do unless the loop halts."""
    return [
        (at + wait, text, 0.9)
        for at in range(60, 4000, 400)
        for wait, text in ((0, "robot resume"), (80, command))
    ]


def test_on_a_virtual_clock_the_drive_ticks_in_step_with_the_microphone(tmp_path):
    robot = Robot(tmp_path, [(440, "stop", None)], drive=FORWARD, clock=VirtualClock())
    started = time.monotonic_ns()
    assert robot.run(seconds="10") == 0
    assert time.monotonic_ns() - started < 2_000 * MS, "virtual time: no waiting"
    ticks = 10_000 // SETTINGS["period_ms"]
    assert 2 * ticks <= robot.beats <= 2 * ticks + 10, "a write per wheel per tick, and the stops'"
    names = [thread.name for thread in threading.enumerate()]
    assert DRIVE_THREAD not in names, "no control thread"


# --- The clock: real time without the pauses of a busy machine -------------------------------------


class ScriptedTime:
    """``time`` for :mod:`tests.voice_doubles`: a monotonic clock that moves only when told to, and
    sleeps by moving it."""

    def __init__(self):
        self.ns = 10**12
        self.slept = []

    def monotonic_ns(self):
        return self.ns

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.ns += round(seconds * 1e9)


@pytest.fixture
def scripted_time(monkeypatch):
    scripted = ScriptedTime()
    monkeypatch.setattr(voice_doubles, "time", scripted)
    return scripted


def test_the_pause_skipping_clock_keeps_real_time_between_close_readings(scripted_time):
    clock = PauseSkippingClock()
    before = clock.now_ns()
    for step in (20 * MS, 50 * MS, 1):
        scripted_time.ns += step
        clock.now_ns()
    assert clock.now_ns() - before == 70 * MS + 1


def test_the_pause_skipping_clock_counts_a_pause_as_50_ms(scripted_time):
    clock = PauseSkippingClock()
    before = clock.now_ns()
    scripted_time.ns += 400 * MS  # nobody read the time: the process was stalled
    assert clock.now_ns() - before == 50 * MS
    scripted_time.ns += 20 * MS
    assert clock.now_ns() - before == 70 * MS, "real time again after the pause"


def test_the_pause_skipping_clock_counts_all_of_a_sleep_on_it(scripted_time):
    clock = PauseSkippingClock()
    before, started = clock.now_ns(), scripted_time.ns
    clock.sleep_ns(200 * MS)
    assert clock.now_ns() - before == 200 * MS
    assert scripted_time.ns - started == 200 * MS, "and no longer in real time"
    assert max(scripted_time.slept) <= 0.025, "in steps no pause cap cuts short"


@LIBC
def test_on_the_pause_skipping_clock_a_stall_while_driving_changes_nothing(tmp_path):
    robot = Robot(tmp_path, [(440, "stop", None)], drive=FORWARD, clock=PauseSkippingClock())
    robot.stall_at_read = 15  # while the wheels turn
    assert robot.run(seconds="1.6") == 0
    assert "behind the microphone" not in robot.out.getvalue()
    (halt,) = robot.lines("halt", since_driving=True)
    assert "stop heard" in halt


def test_resume_then_a_command_drives_both_wheels_and_stop_halts_them(tmp_path):
    robot = Robot(tmp_path, [(440, "stop", None)], drive=FORWARD)
    assert robot.run(seconds="1.6") == 0, robot.err.getvalue()
    assert robot.order == ["model", "guardian", "board", "microphone"], (
        "no backlog, no plate held for it, and none opened without a guardian"
    )
    left, right = max(robot.duties, key=lambda pair: abs(pair[0]))
    assert left == pytest.approx(0.5, abs=0.01) and right == pytest.approx(-0.5, abs=0.01)
    once = len(robot.lines("resume")) == 1 and robot.lines("ignore") == []
    assert once or "behind the microphone" in robot.out.getvalue(), "heard the first time"
    (halt,) = robot.lines("halt", since_driving=True)
    assert "stop heard" in halt and "left +0.00 right +0.00" in halt
    assert robot.duties[-1] == (0.0, 0.0), "stopped by the halt, before the end"
    assert "left +0.50 right -0.50" in robot.out.getvalue(), "the duties written, signs and all"
    robot.assert_stopped()


def test_it_starts_halted_so_a_first_command_moves_nothing(tmp_path):
    robot = Robot(tmp_path, [(60, "robot forward", 0.9)])
    assert robot.run(seconds="0.5") == 0
    (started,) = robot.lines("halt")
    assert "not started" in started
    assert robot.lines("voice stop") == ["   0.00 s  voice stop accepted: halted"], (
        "voice's own stop, on the first tick: only its resume lifts it"
    )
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


def test_on_the_listeners_own_thread_a_resume_a_move_and_a_stop_drive_and_stop_the_wheels(tmp_path):
    """The tool as it runs on the robot, in real time: the listener and the drive each on a thread
    of their own beside the runner."""
    robot = Robot(tmp_path, [(440, "stop", None)], drive=FORWARD, clock=PauseSkippingClock())
    assert robot.run(seconds="1.6") == 0, robot.err.getvalue()
    out = robot.out.getvalue()
    assert robot.lines("voice stop")[0].endswith("voice stop accepted: halted"), "the start"
    assert "voice resume accepted: resumed" in out
    assert "voice drive accepted: took the drive" in out
    (halt,) = robot.lines("halt", since_driving=True)
    assert "stop heard" in halt
    assert robot.lines("voice drive ended", since_driving=True)[-1].endswith("stopped by voice")
    assert robot.drove() and robot.duties[-1] == (0.0, 0.0), "stopped by the halt, before the end"
    assert re.fullmatch(
        r"\d+ ticks of 50 ms: the longest \d+\.\d ms, \d+ overran", out.splitlines()[-1]
    )
    assert robot.at_close == [(0.0, 0.0)]
    robot.assert_stopped()
    assert LISTENER_THREAD not in [thread.name for thread in threading.enumerate()], "it ended"


THREAD_EXITS = {
    "microphone": (MicrophoneError("device unplugged"), 1),
    "recogniser": (RuntimeError("decoder failed"), 1),
    "ctrl_c": (KeyboardInterrupt(), 130),
}


@pytest.mark.parametrize(("error", "code"), THREAD_EXITS.values(), ids=THREAD_EXITS)
def test_an_error_on_the_listeners_thread_ends_the_run_and_stops_the_wheels_first(
    tmp_path, error, code
):
    """Voice alone: the run ends with the listener, then the tool exits as for that error (the
    maintainer's decision, 2026-12-23)."""
    robot = Robot(tmp_path, drive=FORWARD, when_driving=raises(error), clock=PauseSkippingClock())
    started = robot.clock.now_ns()
    assert robot.run(seconds="20") == code, robot.err.getvalue()
    assert robot.clock.now_ns() - started < 5_000 * MS, "it ended with the listener"
    assert robot.drove() and robot.at_close == [(0.0, 0.0)]
    if code == 1:
        assert str(error) in robot.err.getvalue()
        assert "voice not listening:" in robot.out.getvalue()
    robot.assert_stopped()


def test_a_hung_recogniser_stops_the_wheels_within_about_0_3_s(tmp_path):
    """No frame is done: the listener's watch halts the drive once ``max_lag_ns`` (250 ms) has
    passed with none, checked every 50 ms (VOICE-5)."""

    def hang(robot):
        robot.hang_ns = 800 * MS

    robot = Robot(tmp_path, drive=FORWARD, when_driving=hang, clock=PauseSkippingClock())
    assert robot.run(seconds="2") == 0, robot.err.getvalue()
    (hung_ns, wheels), *after = robot.hung
    assert all(wheels), "driving when the recogniser hung"
    stopped_ns = next(now for now, pair in after if pair == (0.0, 0.0))
    assert 200 * MS <= stopped_ns - hung_ns <= 400 * MS
    assert "not listening: no frame in" in robot.lines("halt", since_driving=True)[0]
    robot.assert_stopped()


def test_a_turn_ends_with_its_lease_and_the_loop_goes_on(tmp_path):
    robot = Robot(tmp_path, drive="robot turn left")
    assert robot.run(seconds="2.6") == 0  # a 3 s lease, a move's, would not end in it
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


@pytest.fixture
def heeded_signals():
    """The signals as a terminal's process has them: one started by ``nohup`` ignores SIGHUP, one
    in a shell's ``$(...)`` SIGTSTP, and the tool leaves an ignored signal ignored."""
    with heeded((signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGQUIT, signal.SIGTSTP)):
        yield


@needs_posix_signals
@pytest.mark.usefixtures("heeded_signals")
@pytest.mark.parametrize(("where", "act", "code"), EXITS.values(), ids=EXITS)
def test_every_exit_stops_the_wheels_before_the_microphone_closes(tmp_path, where, act, code):
    """Closing arecord can take 2.5 s: a robot must not drive on meanwhile."""
    robot = Robot(tmp_path, drive=FORWARD, **{where: act})
    try:
        got = robot.run(seconds="3")
    except SystemExit as exit_:
        got = exit_.code
    assert robot.when_driving is None and robot.on_print is None, (
        f"the exit was never tried: ended with {got}, {robot.err.getvalue()!r}\n{robot.out.getvalue()}"
    )
    assert got == code, robot.err.getvalue()
    assert robot.drove()
    assert robot.at_close == [(0.0, 0.0)]
    robot.assert_stopped()


@needs_posix_signals
@pytest.mark.usefixtures("heeded_signals")
def test_ctrl_c_with_the_drives_own_control_thread_stops_the_wheels_first(tmp_path):
    """The exits above tick the drive on a virtual clock; on the robot it ticks on its own thread."""
    robot = Robot(tmp_path, drive=FORWARD, when_driving=sends("SIGINT"), clock=PauseSkippingClock())
    assert robot.run(seconds="3") == 130
    assert robot.drove() and robot.at_close == [(0.0, 0.0)]
    robot.assert_stopped()


@needs_posix_signals
@pytest.mark.usefixtures("heeded_signals")
@pytest.mark.parametrize("read", [1, 5])
def test_a_stall_before_the_wheels_turn_only_delays_the_drive(tmp_path, read):
    """A busy machine stalls the process and the loop rightly halts: the tests of an exit must
    still see the wheels turn. Read 1 is before the resume, read 5 between it and the command."""
    robot = Robot(tmp_path, drive=FORWARD, when_driving=sends("SIGINT"), clock=MonotonicClock())
    robot.stall_at_read = read
    assert robot.run(seconds="3") == 130
    first = robot.lines("halt")[1]  # after the start's
    stalled = (
        "behind the microphone" in first or "not listening" in first
    )  # the listener, its watch
    assert stalled, "the stall was long enough"
    assert robot.drove()
    robot.assert_stopped()


def test_the_end_of_the_run_in_mid_command_stops_the_wheels_first(tmp_path):
    robot = Robot(tmp_path, drive=FORWARD)  # said once: the loop must keep the watchdog fed
    assert robot.run(seconds="1.2") == 0
    assert all(robot.duties[-1]), "still driving when the time was up"
    assert robot.at_close == [(0.0, 0.0)]
    robot.assert_stopped()


def test_after_lost_audio_nothing_moves_until_voice_recovered_a_resume_and_a_new_command(tmp_path):
    """Lost audio is the listener failing: it halts, and what it hears counts again only after 1 s
    heard whole and in time (the maintainer's decisions, 2026-12-23); then its resume lifts the
    halt, and moves nothing by itself."""
    script = [(540, "robot forward", 0.9), (740, "robot resume", 0.9), (1400, "robot resume", 0.9)]
    robot = Robot(tmp_path, script, drive=FORWARD, when_driving=lambda r: r.mics[0].lose(4000))
    assert robot.run(seconds="2.2") == 0
    assert robot.drove() and len(robot.mics) == 2
    assert robot.at_close[0] == (0.0, 0.0)
    (halt,) = robot.lines("halt", since_driving=True)
    assert "audio lost: 4000 samples dropped" in halt
    assert robot.lines("drive stop", since_driving=True)[0].endswith(
        "halted outside the arbiter"
    ), "a failure is no stop: the halt is held as the drive's"
    ignored = robot.lines("ignore", since_driving=True)
    assert len(ignored) == 2 and all(LISTENER_FAILING in line for line in ignored), (
        "the command and the first resume, heard before voice recovered"
    )
    assert len(robot.lines("resume", since_driving=True)) == 1, "the resume after it counts"
    assert robot.lines("move", since_driving=True) == []
    reopened = next(i for i, pair in enumerate(robot.duties) if all(pair)) + 20
    assert set(robot.duties[reopened:]) == {(0.0, 0.0)}, "the resume alone moves nothing"


def test_a_resume_heard_with_the_lost_audio_does_not_count(tmp_path):
    def lose_audio_around_a_resume(robot):
        robot.mics[0].lose(4000)
        robot.hear_now("robot resume")

    script = [(740, "robot forward", 0.9)]
    robot = Robot(tmp_path, script, drive=FORWARD, when_driving=lose_audio_around_a_resume)
    assert robot.run(seconds="1.9") == 0
    assert robot.lines("resume", since_driving=True) == []
    resume, move = robot.lines("ignore", since_driving=True)
    assert '"robot resume"' in resume and LISTENER_FAILING in resume, "heard, and not counted"
    assert '"robot forward"' in move and LISTENER_FAILING in move
    assert robot.lines("move", since_driving=True) == []
    assert robot.duties[-1] == (0.0, 0.0)


def test_a_microphone_that_cannot_be_reopened_ends_the_run_stopped(tmp_path):
    robot = Robot(
        tmp_path, drive=FORWARD, when_driving=lambda r: r.mics[0].lose(4000), fail_reopen=True
    )
    assert robot.run(seconds="3") == 1
    assert "the microphone is gone" in robot.err.getvalue()
    assert robot.drove()
    robot.assert_stopped()


# The drive ticked on the virtual clock, or on its own thread, whose death the loop must notice.
TICKING = pytest.mark.parametrize(
    "clock", [VirtualClock, PauseSkippingClock], ids=["virtual", "thread"]
)


@TICKING
def test_a_failed_motor_write_ends_the_run_with_its_cause(tmp_path, clock):
    """On its own thread the drive dies of it, and without a check the loop would go on reporting
    moves that drive nothing; ticked on the virtual clock, the error comes out of a microphone read."""

    def break_the_bus(robot):
        peer = robot.sim.spi.peer

        def broken(tx):
            if tx[1:2] == bytes([SPEED]):
                raise SpiError("the SPI write failed")
            return peer(tx)

        robot.sim.spi.connect(broken)

    script = [(740, "robot back", 0.9)]
    robot = Robot(tmp_path, script, drive=FORWARD, when_driving=break_the_bus, clock=clock())
    started = robot.clock.now_ns()
    assert robot.run(seconds="5") == 1
    assert robot.clock.now_ns() - started < 2_000 * MS, "at once, not at the end of the run"
    assert "the SPI write failed" in robot.err.getvalue()
    assert robot.lines("move", since_driving=True) == []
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

    robot = Robot(tmp_path, drive=FORWARD, when_driving=hang_the_bus, clock=PauseSkippingClock())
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
    robot = Robot(tmp_path, drive=FORWARD)
    code = cli.main(
        ["listen", "--drive-config", robot.config, "--model", "unused", "--seconds", "0.1"],
        open_recognizer=robot.open_recognizer,
        open_microphone=robot.open_microphone,
        open_board=pytest.fail,
        open_guardian=pytest.fail,
        clock=robot.clock,
        out=robot.out,
        err=robot.err,
        **robot.ticking(),
    )
    assert code == 0 and robot.out.getvalue().startswith("DRY RUN")


def test_the_guardian_sees_every_write_and_a_clean_close(tmp_path):
    robot = Robot(tmp_path, drive=FORWARD)
    assert robot.run(seconds="1.2") == 0
    assert robot.told == ["armed", "driving", "resting", "closed"]
    assert robot.beats >= 2 * 1.1 / 0.020 * 0.6, "two wheels, every 20 ms, moving or not"
    assert robot.guardian_ended == [(True, (0.0, 0.0))], "it outlives the plate"


def test_without_a_guardian_nothing_is_driven(tmp_path):
    robot = Robot(tmp_path, drive=FORWARD)
    robot.no_guardian = MotorError("The motor guardian was not ready")
    assert robot.run() == 1
    assert "guardian was not ready" in robot.err.getvalue()
    assert robot.order == ["model", "guardian"] and robot.mics == []


@TICKING
def test_a_lost_guardian_ends_the_run_with_the_wheels_stopped(tmp_path, clock):
    def lose(robot):
        robot.lose_guardian = True

    robot = Robot(tmp_path, drive=FORWARD, when_driving=lose, clock=clock())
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
